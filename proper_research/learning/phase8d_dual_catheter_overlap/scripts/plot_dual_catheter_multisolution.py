"""Figures for the multi-solution and adaptive MPC, from the results of dual_catheter_multisolution_study.py and dual_catheter_equilibria.py.

Run: python3 plot_dual_catheter_multisolution.py [names of figures]       with DUAL_CATHETER_SETUP=... for another setting than the usual one
Figures for which a setting has no results are left out. The figures of the paper are drawn by paper/make_figures.py.
"""
from __future__ import annotations

import json
import pickle
import sys
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

import dual_catheter_multisolution_mpc as ms
import dual_catheter_paths as paths
from dual_catheter_multisolution_study import FOLDER
from instrument_spec_dual import SETUP, SETUPS
from plot_dual_catheter_modes import GRID, INK, INNER, MUTED, N_OVERLAP, OUTER
from plot_dual_catheter_multibranch import SKIN, cylinder, spread

HEAD = {"centre": np.array([100.0, 0.0, 0.0]), "semi_axes": np.array([110.0, 76.0, 97.0])}
MIN_RATIO, LOST_MM = paths.MIN_RATIO, 1.0
SETTING = next(name for name, setup in SETUPS.items() if setup is SETUP)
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


def telling_start(path_name) -> str:
    """The start on this path that shows most: from there our controller holds the tip, and as many others as possible lose it."""
    if SETTING == "first_round":
        return {"down": "down 4 0", "loop": "loop 3 0"}.get(path_name, f"{path_name} 3 0")
    ours, rows = "multi-solution MPC", []
    for file in sorted((FOLDER / "compare").glob(f"{path_name} *.json")):
        ends = {c: outcome(run) for c, run in json.loads(file.read_text())["runs"].items()}
        rows.append((ends[ours]["lost"], -sum(e["lost"] or e["snapped"] or e["k"] < 0.9 * ends[ours]["k"] for e in ends.values()), file.stem))
    if not rows:
        raise FileNotFoundError(2, "no runs", str(FOLDER / "compare"))
    return min(rows)[2]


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
PATH_COLORS = {"down": "#0B5FA5", "side branch": "#D55E00", "S-bend": "#00795A", "loop": "#C65B9B"}
PATH_NOTES = {"down": "dips towards the table", "side branch": "turns off to one side", "S-bend": "one side, then the other", "loop": "up, back and down again"}
BOX = np.array([(70, 120), (-32, 30), (-20, 30)], float)                   # forward, lateral, up (mm): all tip paths are in there
AXIS_NAME = ("forward (mm)", "lateral (mm)", "up (mm)")
BAND, FEED = "#C9C9C9", "#8A8A8A"


def tip_paths() -> dict:
    import dual_catheter_multisolution_study as study
    return study.PATHS


def path_points(path) -> tuple[np.ndarray, np.ndarray]:
    """The whole path, and where the tip is every 2 s (mm)."""
    return 1e3 * path.point(np.linspace(0.0, path.length, 400)), 1e3 * path.point(path.travelled[:path.steps + 1:20])


def close_up(fig, where, path, color, zoom=1.0, size=1.0):
    """One path in 3D in the common box, with its shadow on the floor and on the wall behind."""
    ax = fig.add_axes(where, projection="3d", computed_zorder=False)
    ax.patch.set_visible(False)                                            # so that it does not cover the numbers of the panel beside it
    line, dots = path_points(path)
    feed = np.vstack([[BOX[0, 0], 0, 0], line[0]])
    for part, width in ((feed, 1.2), (line, 2.4)):                         # the shadows
        ax.plot(part[:, 0], part[:, 1], BOX[2, 0], color=BAND, lw=width * size, zorder=2)
        ax.plot(part[:, 0], np.full(len(part), BOX[1, 1]), part[:, 2], color=BAND, lw=width * size, zorder=2)
    for p in dots[::2]:
        ax.plot([p[0]] * 2, [p[1]] * 2, [BOX[2, 0], p[2]], color=BAND, lw=0.8, zorder=2)
    ax.plot(*feed.T, color=FEED, lw=2.4 * size, zorder=4)
    ax.plot(*line.T, color=color, lw=4.0 * size, zorder=5, solid_capstyle="round")
    ax.scatter(*dots[1:-1].T, s=20 * size ** 2, color="white", edgecolor=color, linewidth=1.1, zorder=6, depthshade=False)
    ax.scatter(*line[0], s=90 * size ** 2, color="white", edgecolor=color, linewidth=2.2, zorder=7, depthshade=False)
    ax.scatter(*line[-1], s=110 * size ** 2, color=color, edgecolor="white", linewidth=1.2, zorder=7, depthshade=False)
    ax.set(xlim=BOX[0], ylim=BOX[1], zlim=BOX[2])
    ax.set_xticks([80, 100, 120])
    ax.set_yticks([-20, 0, 20])
    ax.set_zticks([-20, 0, 20])
    ax.set(xlabel="forward", ylabel="lateral")
    ax.text(BOX[0, 1], BOX[1, 1], BOX[2, 1] + 2.5, "up", ha="center", fontsize=11)
    ax.set_box_aspect(np.ptp(BOX, axis=1), zoom=zoom)
    ax.view_init(20, -62)
    return ax


def flat_view(ax, across, top=None) -> None:
    """Axes for a view from the side (across = 2) or from above (across = 1), at the same scale in both directions."""
    ax.set_aspect("equal")
    ax.set(xlim=BOX[0], ylim=(BOX[across, 0], top or BOX[across, 1]), xlabel=AXIS_NAME[0], ylabel=AXIS_NAME[across])
    ax.set_xticks(np.arange(70, 121, 10))
    ax.set_yticks(np.arange(-30 if across == 1 else -20, 31, 10))


def plot_paths() -> Path:
    """The designed tip paths, one in each column: in 3D, from the side and from above."""
    every = tip_paths()
    fig = plt.figure(figsize=(18, 16.8))
    for n, (name, color) in enumerate(PATH_COLORS.items()):
        path, left = every[name], 0.055 + 0.238 * n
        line, dots = path_points(path)
        close_up(fig, [left - 0.045, 0.61, 0.265, 0.325], path, color, zoom=1.0)
        fig.text(left + 0.095, 0.965, name, ha="center", fontsize=17, fontweight="bold", color=INK)
        fig.text(left + 0.095, 0.955, f"{PATH_NOTES[name]}\n{1e3 * path.length:.0f} mm in {0.1 * path.steps:.0f} s", ha="center", va="top", fontsize=12.5, color=MUTED, linespacing=1.4)
        for across, bottom, height in ((2, 0.368, 0.2196), (1, 0.05, 0.2724)):     # 1 mm is as long in both
            ax = fig.add_axes([left, bottom, 0.205, height])
            ax.plot([BOX[0, 0], line[0, 0]], [0, 0], color=FEED, lw=2.4, zorder=3)
            ax.plot(line[:, 0], line[:, across], color=color, lw=4.5, zorder=4, solid_capstyle="round")
            ax.plot(dots[1:-1, 0], dots[1:-1, across], "o", color="white", mec=color, mew=1.3, ms=5.5, zorder=5)
            ax.plot(*line[0, [0, across]], "o", color="white", mec=color, mew=2.6, ms=11, zorder=6)
            ax.plot(*line[-1, [0, across]], "o", color=color, mec="white", mew=1.4, ms=13, zorder=6)
            flat_view(ax, across)
            ax.set_ylabel(AXIS_NAME[across] if n == 0 else "")
            ax.set_xlabel(AXIS_NAME[0] if across == 1 else "")
    for y, text in ((0.77, "in 3D"), (0.478, "from the side"), (0.186, "from above")):
        fig.text(0.0, y, text, rotation=90, va="center", ha="right", fontsize=15, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=INK, lw=4, label="reference path of the inner tip"),
                        Line2D([], [], color=INK, marker="o", mfc="white", mew=2.6, ms=11, ls="", label="start"), Line2D([], [], color=INK, marker="o", ms=11, ls="", label="end, then held for 5 s"),
                        Line2D([], [], color=INK, marker="o", mfc="white", mew=1.3, ms=5.5, ls="", label="every 2 s"),
                        Line2D([], [], color=FEED, lw=2.4, label="catheter, straight from the insertion point"), Line2D([], [], color=BAND, lw=2.4, label="shadow")],
               loc="lower center", bbox_to_anchor=(0.5, -0.025), ncol=6, fontsize=12.5)
    return save(fig, "paths")


def plot_random_paths() -> Path:
    """The 16 random tip paths in the same box."""
    fig = plt.figure(figsize=(18, 18.6))
    names = [n for n in tip_paths() if n not in PATH_COLORS]
    for n, name in enumerate(names):
        path = tip_paths()[name]
        ax = close_up(fig, [0.245 * (n % 4), 0.765 - 0.245 * (n // 4), 0.255, 0.235], path, "#0B5FA5", zoom=1.02, size=0.85)
        ax.text2D(0.06, 0.93, name, transform=ax.transAxes, fontsize=13.5, fontweight="bold")
        ax.text2D(0.06, 0.865, f"{1e3 * path.length:.0f} mm", transform=ax.transAxes, fontsize=11.5, color=MUTED)
    fig.legend(handles=[Line2D([], [], color="#0B5FA5", lw=4, label="reference path of the inner tip"),
                        Line2D([], [], color="#0B5FA5", marker="o", mfc="white", mew=2.2, ms=9, ls="", label="start"), Line2D([], [], color="#0B5FA5", marker="o", ms=9, ls="", label="end"),
                        Line2D([], [], color=FEED, lw=2.4, label="catheter, straight from the insertion point"), Line2D([], [], color=BAND, lw=2.4, label="shadow on the floor and on the wall")],
               loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=5, fontsize=12.5)
    return save(fig, "paths_random")


def plot_catheters() -> Path:
    """The two catheters to scale, cut open along their length and across the outer magnet: with the ring of the paper and with the one in use."""
    from matplotlib.patches import Circle, Rectangle
    import instrument_spec_dual as spec
    mm = lambda part: (1e3 * part.outer_diameter_m, 1e3 * part.inner_diameter_m)
    inner, outer, small = mm(spec.INNER_SHAFT), mm(spec.OUTER_SHAFT), mm(spec.INNER_MAGNET)
    end_outer, end_inner, length, bad = 9.0, 19.0, 1e3 * spec.INNER_MAGNET.length_m, "#CC1F1A"
    fig = plt.figure(figsize=(18, 9.4))
    for row, (ring, long, title) in enumerate(((small, length, "a  Two rings from the paper: the inner catheter does not fit through the outer one"),
                                               (mm(spec.OUTER_MAGNET), 1e3 * spec.OUTER_MAGNET.length_m, "b  The outer ring now in use, as wide as the outer catheter: it fits"))):
        side, cut = fig.add_axes([0.02, 0.555 - 0.48 * row, 0.70, 0.40]), fig.add_axes([0.75, 0.555 - 0.48 * row, 0.24, 0.40])
        for sign in (-1, 1):
            for (wide_mm, bore), start, stop, color, alpha in ((outer, 0, end_outer, OUTER, 0.75), (inner, 0, end_inner, INNER, 0.75), (small, end_inner, end_inner + length, INK, 1.0), (ring, end_outer, end_outer + long, INK, 1.0)):
                low = bore / 2 if sign > 0 else -wide_mm / 2
                side.add_patch(Rectangle((start, low), stop - start, (wide_mm - bore) / 2, fc=color, ec="white", lw=1.0, alpha=alpha, zorder=3))
            if ring[1] < inner[0]:
                side.add_patch(Rectangle((end_outer, ring[1] / 2 if sign > 0 else -inner[0] / 2), long, (inner[0] - ring[1]) / 2, fc=bad, ec="none", zorder=5))
        for place, way in ((end_inner + length / 2, 1), (end_outer + long / 2, -1)):   # the tip magnets face opposite ways
            side.annotate("", (place + 0.9 * way, -2.35), (place - 0.9 * way, -2.35), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.4))
        side.set(xlim=(-0.3, 23.2), ylim=(-3.3, 3.3), aspect="equal")
        side.set_title(title, fontsize=15)
        side.annotate(f"outer catheter\n{outer[0]:g} mm outside, {outer[1]:g} mm inside", (3.4, outer[0] / 2), xytext=(3.4, 2.15), ha="center", va="bottom", fontsize=12.5)
        side.annotate(f"inner catheter\n{inner[0]:g} mm outside, {inner[1]:g} mm inside", (15.6, inner[0] / 2), xytext=(15.6, 1.15), ha="center", va="bottom", fontsize=12.5)
        side.annotate(f"inner ring magnet\n{small[0]:g} mm outside, {small[1]:g} mm hole, {length:g} mm long", (end_inner + length / 2, small[0] / 2), xytext=(end_inner + 1.9, 1.95), ha="center", va="bottom", fontsize=12.5,
                      arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
        side.annotate(f"outer ring magnet\n{ring[0]:g} mm outside, {ring[1]:g} mm hole, {long:g} mm long", (end_outer + long / 2, ring[0] / 2), xytext=(end_outer + 1.4, 2.15), ha="center", va="bottom", fontsize=12.5,
                      arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
        cut.add_patch(Circle((0, 0), ring[0] / 2, fc=INK, ec="none"))
        cut.add_patch(Circle((0, 0), ring[1] / 2, fc="white", ec="none"))
        cut.add_patch(Circle((0, 0), inner[0] / 2, fc=bad if ring[1] < inner[0] else INNER, ec="none", alpha=1.0 if ring[1] < inner[0] else 0.75))
        if ring[1] < inner[0]:
            cut.add_patch(Circle((0, 0), ring[1] / 2, fc="white", ec="none"))
        cut.add_patch(Circle((0, 0), inner[1] / 2, fc="white", ec=INNER, lw=1.2))
        cut.add_patch(Circle((0, 0), outer[0] / 2, fc="none", ec=OUTER, lw=2.0, ls=(0, (4, 3))))
        cut.set(xlim=(-2.6, 2.6), ylim=(-2.6, 2.6), aspect="equal")
        room = (ring[1] - max(small[0], inner[0])) / 2                     # the tip magnet of the inner catheter has to pass as well
        cut.set_title("across the outer magnet\n" + (f"{room:g} mm of room around the inner magnet" if room > 0 else f"the hole is {inner[0] - ring[1]:.1f} mm too narrow"), fontsize=13)
        for ax in (side, cut):
            ax.axis("off")
        side.plot([0, 2], [-3.0, -3.0], color=INK, lw=2.4)
        side.annotate("2 mm", (1.0, -2.9), ha="center", va="bottom", fontsize=11.5)
    fig.legend(handles=[Line2D([], [], color=OUTER, lw=9, alpha=0.75, label="outer catheter"), Line2D([], [], color=INNER, lw=9, alpha=0.75, label="inner catheter"),
                        Line2D([], [], color=INK, lw=9, label="ring magnets; arrow: the way they face"), Line2D([], [], color=bad, lw=9, label="where both would have to be"),
                        Line2D([], [], color=OUTER, lw=2, ls=(0, (4, 3)), label="outside of the outer catheter")], loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=5, fontsize=12.5)
    return save(fig, "catheters")


def plot_tip_magnets() -> Path:
    """What the two tip magnets do to each other, from check_tip_magnets.py: exact, in the model, and with a point dipole for each of them."""
    from matplotlib.patches import Rectangle
    import instrument_spec_dual as spec
    data, model, dipole = np.load(FOLDER / "tip_magnets.npz"), "#0B5FA5", "#D55E00"
    curves, poses = data["push"], data["poses"][~np.isnan(data["poses"][:, 1])]
    gaps = np.unique(poses[:, 0])
    per_gap = lambda column, how: np.array([how(x[~np.isnan(x)]) if (~np.isnan(x)).any() else np.nan for x in (poses[poses[:, 0] == g, column] for g in gaps)])
    fig = plt.figure(figsize=(18, 9.2))
    where = lambda ax, x, y, text, **style: ax.annotate(text, (x, y), fontsize=12, **style)

    radii = lambda part: (500.0 * part.inner_diameter_m, 500.0 * part.outer_diameter_m)
    parts = ((spec.OUTER_SHAFT, OUTER, 0.75, None), (spec.OUTER_MAGNET, INK, 1.0, 0.0), (spec.INNER_SHAFT, INNER, 0.75, None), (spec.INNER_MAGNET, INK, 1.0, 1.0))
    for n, gap in enumerate((3.0, 1.4, 0.9, 0.5)):
        ax = fig.add_axes([0.03 + 0.24 * n, 0.67, 0.225, 0.29])
        for part, color, alpha, magnet in parts:
            low, high = radii(part)
            at = 0.0 if part in (spec.OUTER_SHAFT, spec.OUTER_MAGNET) else gap
            left, width = (-2.5, at + 2.5) if magnet is None else (at, 1e3 * part.length_m)
            for y in (low, -high):
                ax.add_patch(Rectangle((left, y), width, high - low, fc=color, ec="white", lw=1.0, alpha=alpha, zorder=2 if magnet is None else 3))
        force = np.interp(gap, curves[:, 0], curves[:, 1])
        if abs(force) > 5:
            ax.annotate("", (gap + 1.0 + (1.3 if force > 0 else -1.3), 0), (gap + 1.0, 0), arrowprops=dict(arrowstyle="-|>", color=dipole, lw=3, mutation_scale=20), zorder=5)
        ax.set(xlim=(-2.5, 6.4), ylim=(-2.0, 2.6), aspect="equal")
        ax.axis("off")
        ax.set_title(f"$L_i - L_o$ = {gap:g} mm: " + (f"pushed out with {force:.0f} mN" if force > 5 else "no push" if abs(force) < 5 else f"pulled in with {-force:.0f} mN"), fontsize=13, loc="left")
        if n == 0:
            where(ax, 0.5, 2.0, "ring of the outer catheter", ha="center")
            where(ax, gap + 1.0, 1.25, "inner tip magnet", ha="center")

    axes = [fig.add_axes([0.05 + 0.33 * n, 0.09, 0.275, 0.47]) for n in range(3)]
    ax = axes[0]
    ax.axhline(0, color=MUTED, lw=1)
    ax.plot(curves[:, 0], curves[:, 1], color=INK, lw=7, alpha=0.25)
    ax.plot(curves[:, 0], curves[:, 2], color=model, lw=2)
    ax.plot(curves[:, 0], curves[:, 3], color=dipole, lw=2, ls="--")
    where(ax, 2.9, 170, "a point dipole for each", color=dipole)
    where(ax, 1.35, -300, "model: charges on the end faces,\non top of the exact push (grey)", color=model, va="center")
    ax.set(ylim=(-700, 250), ylabel="push on the inner tip magnet (mN)", title="a  They push each other apart, but the ring\npulls the inner magnet in when it is close")
    ax = axes[1]
    ax.axhline(MIN_RATIO, color=MUTED, lw=1.4, ls="--")
    where(ax, 9.8, MIN_RATIO - 0.02, "smallest ratio that a plan may have", ha="right", va="top", color=MUTED)
    ax.plot(poses[:, 0], poses[:, 1], ".", color=INK, ms=5, alpha=0.25)
    ax.plot(gaps, per_gap(1, np.median), color=INK, lw=7, alpha=0.25)
    ax.plot(gaps, per_gap(2, np.median), color=model, lw=2)
    where(ax, 9.8, 0.13, "dots: exact, 60 poses of the external magnet\ngrey line: their median", ha="right", va="center")
    where(ax, 9.8, 0.045, "median of the model", ha="right", va="center", color=model)
    ax.set(ylim=(0, 1.05), ylabel="lowest stiffness ratio", title="b  The tube between them gets soft while\nthe inner magnet slides into the ring")
    ax = axes[2]
    for column, color in ((6, dipole), (3, model)):
        ax.plot(gaps, per_gap(column, np.max), color=color, lw=2, marker="o", ms=5)
        ax.plot(gaps, per_gap(column, np.median), color=color, lw=2, ls=":")
    where(ax, 3.3, 4.5, "point dipoles, largest of 60 poses", color=dipole)
    where(ax, 4.4, 0.021, "their median", color=dipole)
    where(ax, 2.6, 0.004, "model, largest", color=model)
    where(ax, 1.8, 0.0002, "median", color=model)
    ax.set(yscale="log", ylim=(1e-4, 100), ylabel="error of the inner tip (mm)", title="c  Dipoles put the tip up to centimetres off,\nthe charges at most 0.2 mm")
    for ax in axes:
        ax.set(xlim=(0, 10), xlabel="$L_i - L_o$ (mm)")
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
    return save(fig, "tip_magnets")


def plot_tracking() -> Path:
    """One start on each designed path: where each controller really takes the tip, on top of its reference path."""
    rows = tuple((telling_start(name), across) for name, across in (("down", 2), ("side branch", 1), ("S-bend", 1), ("loop", 2)))
    fig, axes = plt.subplots(len(rows), len(CONTROLLERS), figsize=(18, 17), layout="constrained")
    for i, (name, across) in enumerate(rows):
        data = json.loads((FOLDER / "compare" / f"{name}.json").read_text())
        line, _ = path_points(tip_paths()[data["path"]])
        for ax, (c, color) in zip(axes[i], CONTROLLERS.items()):
            run = data["runs"][c]
            tip, end = np.array(run["tip_mm"]), outcome(run)
            ax.plot([BOX[0, 0], line[0, 0]], [0, 0], color=FEED, lw=1.6, zorder=2)
            ax.plot(line[:, 0], line[:, across], color=BAND, lw=11, zorder=2, solid_capstyle="round")
            ax.plot(tip[:, 0], tip[:, across], color=color, lw=1.8, zorder=4)
            landed = tip[[s["step"] + 1 for s in run["snaps"]]]
            if len(landed):
                ax.plot(landed[:, 0], landed[:, across], "x", color=color, ms=8, mew=2.0, zorder=5)
            ax.plot(*tip[-1, [0, across]], "o", color=color, mec="white", mew=1.4, ms=12, zorder=6)
            what = "follows" if not end["lost"] else "1 snap" if end["snaps"] == 1 else f"{end['snaps']} snaps" if end["snaps"] else "loses the path"
            ax.annotate(f"{what}\nends at {end['k']:.{0 if end['k'] >= 9.5 else 1}f} mN/m", (0.04, 0.04), xycoords="axes fraction", fontsize=13, linespacing=1.4,
                        fontweight="bold" if end["lost"] or c == "multi-solution MPC" else "normal")
            flat_view(ax, across, top=34)
            ax.set_xlabel(AXIS_NAME[0] if i == len(rows) - 1 else "")
            if ax is not axes[i, 0]:
                ax.set_ylabel("")
            if i == 0:
                ax.set_title(CONTROLLER_NAME[c].replace(", ", ",\n").replace(" with", "\nwith").replace("-Jacobian ", "-Jacobian\n"), fontsize=14, loc="center")
        axes[i, 0].set_ylabel(f"{AXIS_NAME[across]}, seen {'from the side' if across == 2 else 'from above'}")
        axes[i, 0].annotate(data["path"], (-0.34, 0.5), xycoords="axes fraction", rotation=90, ha="right", va="center", fontsize=16, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=BAND, lw=11, label="reference path of the inner tip"), Line2D([], [], color=INK, lw=1.8, label="where the tip really goes"),
                        Line2D([], [], color=INK, marker="x", ls="", ms=8, mew=2.0, label="where it lands after a snap"),
                        Line2D([], [], color=INK, marker="o", ls="", ms=12, label="where it ends")], loc="outside lower center", ncol=4, fontsize=13)
    return save(fig, "tracking")


# ---------------------------------------------------------------------------
# 1. The predictions: every path the MPC can choose from, with its energy
# ---------------------------------------------------------------------------
def plot_every_prediction() -> list[Path]:
    """One figure for each path from which there was more than one plan."""
    names = [p["path"] for p in json.loads((FOLDER / "equilibria.json").read_text())["predictions"]]
    return [plot_predictions(name) for name in dict.fromkeys(names) if names.count(name) > 1] or "predictions: only one plan from every start that was followed"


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
    ax.plot(*tip.T, color=INK, lw=3.2, zorder=6)
    place, side = (tip[-1] - [0, 0, 9], "center") if path_name == "down" else (tip[0] - [0, 0, 5], "left")   # clear of the magnet's paths
    ax.text(*place, "reference path\nof the tip", fontsize=11, ha=side, va="top", zorder=9, linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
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
def plot_driven(path_name="side branch") -> Path:
    name = telling_start(path_name)
    data = json.loads((FOLDER / "compare" / f"{name}.json").read_text())
    runs = {c: r for c, r in data["runs"].items() if "failed" not in r}
    fig = plt.figure(figsize=(18, 14.6))
    ax = scene(fig, [-0.01, 0.365, 0.52, 0.64])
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
    line, _ = path_points(tip_paths()[data["path"]])
    ax.plot(*line.T, color=INK, lw=3.0, zorder=6)
    ax.text2D(0.03, 0.93, "a  Path of the external magnet around the head", transform=ax.transAxes, fontsize=13, fontweight="bold")

    for across, left, title in ((2, 0.045, "b  Reference and tip, from the side"), (1, 0.305, "c  The same from above")):
        ax = fig.add_axes([left, 0.055, 0.21, 0.262], anchor="SW")
        ax.plot([BOX[0, 0], line[0, 0]], [0, 0], color=FEED, lw=1.6, zorder=2)
        ax.plot(line[:, 0], line[:, across], color=BAND, lw=13, zorder=2, solid_capstyle="round")
        for c in order:
            tip = np.array(runs[c]["tip_mm"])
            landed = tip[[s["step"] + 1 for s in runs[c]["snaps"]]].reshape(-1, 3)
            ax.plot(tip[:, 0], tip[:, across], color=CONTROLLERS[c], lw=2.6 if c == "multi-solution MPC" else 1.5, zorder=4 if c == "multi-solution MPC" else 3)
            ax.plot(landed[:, 0], landed[:, across], "x", color=CONTROLLERS[c], ms=8, mew=2.0, zorder=5)
        flat_view(ax, across, top=34)
        ax.set_title(title, fontsize=13)

    panels = (("error_mm", 1.0, "d  Tip error (mm)", (0.001, 60)), ("k", 1e3, "e  Stiffness of the tip (mN/m)", (0.3, 200)),
              ("stiffness_ratio", 1.0, "f  Stiffness ratio: 1 without magnets, 0 at a snap", (0, 1)))
    end = len(best["k"]) - 1
    for i, (key, scale, title, limits) in enumerate(panels):
        ax = fig.add_axes([0.585, 0.715 - 0.33 * i, 0.31, 0.245])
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
    handles += [Line2D([], [], color=MUTED, marker="x", ls="", ms=8, mew=2, label="the beam snaps"), Line2D([], [], color=INK, lw=3, label="reference path of the tip, in a"),
                Line2D([], [], color=BAND, lw=11, label="reference path of the tip, in b and c")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.47, -0.055), ncol=4, fontsize=12)
    return save(fig, f"driven_{name.replace(' ', '_')}")


def plot_snaps() -> Path:
    """The first snap of a driven path: every shape that the beam could take, and the energy that keeps it where it is."""
    runs = {r["controller"]: r for r in json.loads((FOLDER / "equilibria.json").read_text())["runs"]}
    snapped, safe = runs["inverse Jacobian"], runs["multi-solution MPC"]
    dark, blue, ridge, other = CONTROLLERS["inverse Jacobian"], CONTROLLERS["multi-solution MPC"], "#D55E00", "#5CC2A0"
    if not snapped["snaps"]:
        return "snaps: no snap in the run that was followed"
    first = snapped["snaps"][0]["step"]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(18, 5.6), width_ratios=[1.25, 1, 1], layout="constrained")

    left.plot(np.array(snapped["tip_mm"])[:, 1], color=dark, lw=1.8)
    left.plot(np.array(safe["tip_mm"])[:, 1], color=blue, lw=3.0)
    left.axvspan(first - 10, first + 2, color=GRID, alpha=0.7, lw=0, zorder=0)
    left.annotate("b, c", (first - 4, 0.98), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=12)
    seconds(left, len(safe["k"]) - 1)
    left.set(xlabel="time (s)", ylabel="lateral position (mm)")
    left.set_title("a  The inner tip along the whole path", fontsize=13)
    many = len(snapped["snaps"])
    left.legend(handles=[Line2D([], [], color=dark, lw=1.8, label=f"{CONTROLLER_NAME['inverse Jacobian']}: {many} snap{'s' * (many > 1)}"),
                         Line2D([], [], color=blue, lw=3.0, label=f"{CONTROLLER_NAME['multi-solution MPC']}: none")], loc="lower left" if SETTING == "first_round" else "lower right", fontsize=11)

    near = [e for e in snapped["places"] if first - 10 <= e["step"] <= first]
    low = lambda e: [s for s in e["saddles"] if s["energy_uJ"] < 5.0]      # not the beam folded back on itself
    side = lambda s: s["tip_mm"][1]
    middle.plot([e["step"] for e in near], [side(e["stable"][0]) for e in near], color=dark, lw=3.0, zorder=4)
    middle.annotate("", (first + 1, snapped["tip_mm"][first + 1][1]), (first, side(near[-1]["stable"][0])),
                    arrowprops=dict(arrowstyle="-|>", color=dark, lw=2.0, ls="--"), zorder=5)
    middle.annotate("snap", (first + 1.05, 0.5 * (side(near[-1]["stable"][0]) + snapped["tip_mm"][first + 1][1])), fontsize=12)
    middle.plot(*np.array([(e["step"], side(s)) for e in near for s in e["stable"][1:]]).T, "o", color=other, ms=8, mec="white", mew=0.8, zorder=3)
    middle.plot(*np.array([(e["step"], side(s)) for e in near for s in low(e)]).T, "o", mfc="white", mec=ridge, mew=2.0, ms=7, zorder=3)
    shown = [side(s) for e in near for s in (*e["stable"], *low(e))] + [snapped["tip_mm"][first + 1][1]]
    middle.set(xlabel="time (s)", ylabel="lateral position (mm)", xlim=(first - 10, first + 2), ylim=(min(shown) - 3, max(shown) + 0.45 * np.ptp(shown)))
    middle.set_title("b  All shapes the beam can take", fontsize=13)
    middle.legend(handles=[Line2D([], [], color=dark, lw=3.0, label="the shape it has"),
                           Line2D([], [], color=other, marker="o", ls="", ms=8, label="another stable shape"),
                           Line2D([], [], mfc="white", mec=ridge, mew=2, marker="o", ls="", ms=7, label="the ridge between them")], loc="upper left", fontsize=11)

    wall = np.array([(e["step"], 1e3 * e["barrier_uJ"]) for e in near if e["barrier_uJ"] is not None])
    right.plot(*wall.T, "o-", color=ridge, lw=2.4, ms=7, mec="white", mew=0.8)
    for step, value in wall:
        label = f"{value:.0f}" if value >= 9.5 else f"{value:.1f}" if value >= 0.95 else f"{value:.1g}"
        right.annotate(label, (step, value), xytext=(7, 5), textcoords="offset points", fontsize=11)
    right.set_yscale("log")
    right.set(xlabel="time (s)", ylabel="energy barrier (nJ)", xlim=(first - 10, first + 2), ylim=(min(0.05, 0.5 * wall[:, 1].min()), 100))
    levels = [v for v in (0.01, 0.1, 1, 10, 100) if v > right.get_ylim()[0]]
    right.set_yticks(levels, [f"{v:g}" for v in levels])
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
    repelled = [d for d in data if "repel" in d["kind"]]
    panels = 2 + bool(repelled)
    fig, (left, *bars) = plt.subplots(1, panels, figsize=(18, 5.6), width_ratios=[2.6, 1, 1][:panels], layout="constrained")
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
    counts = [[sum(o["lost"] or o["snapped"] for _, o in results[c]) for c in CONTROLLERS],
              [sum(not (o["lost"] or o["snapped"]) and d["runs"][c]["alignment"][-1] >= 0.5 for d, o in results[c] if "repel" in d["kind"]) for c in CONTROLLERS]]
    titles = "b  Tip snapped or lost", "c  From repulsion to attraction, tip held"
    for ax, values, title, of in zip(bars, counts, titles, (f"of all {len(data)} runs", f"of the {len(repelled)} runs that start in repulsion")):
        ax.barh(range(len(CONTROLLERS)), values, height=0.6, color=list(CONTROLLERS.values()))
        for n, value in enumerate(values):
            ax.annotate(str(value), (value, n), xytext=(6, 0), textcoords="offset points", va="center")
        ax.set_yticks(range(len(CONTROLLERS)), [])
        ax.set_ylim(left.get_ylim())
        ax.set_xlim(0, 1.15 * max(*values, 1))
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
    """Tip error (mm) while the tip moves, without the first 1.6 s in which the robot brings the tip to its path. LOST if the run could not be
    finished."""
    if "failed" in run:
        return LOST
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
                ax.plot(np.maximum(values, 0.06), [y] * len(values), "o", color=LEVELS[level], ms=8, mec="white", mew=0.8, alpha=0.85, zorder=3)
                if len(values):
                    middle = np.median(values)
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


# ---------------------------------------------------------------------------
# 5. Contact with the vessel wall: is the model of the wall right, and what does contact do to the closed loop?
# ---------------------------------------------------------------------------
NODE_COLOR, PUSH, TUBE = {10: "#D55E00", 73: "#0B5FA5"}, "#C2185B", "#A9AEB5"


def outline(line, radius) -> tuple[np.ndarray, np.ndarray]:
    """The two sides of a tube of this radius around a line in the plane."""
    t, radius = np.gradient(line, axis=0), np.broadcast_to(radius, len(line))
    normal = np.column_stack([-t[:, 1], t[:, 0]]) / np.linalg.norm(t, axis=1)[:, None]
    sides = line + radius[:, None] * normal, line - radius[:, None] * normal
    inside = lambda side: np.any(np.linalg.norm(side[:, None] - line, axis=2) < 0.995 * radius, axis=1)        # little loops at the kinks of the line
    return tuple(side[~inside(side)] for side in sides)


def dots(ax, y, values, color, height=0.13, low=0.0) -> None:
    """One mark per value along a row, and a line at the median."""
    values = np.maximum(np.asarray(values, float), low)
    ax.plot(values, y + np.linspace(-0.6, 0.6, len(values)) * height, "o", color=color, ms=7, mec="white", mew=0.7, alpha=0.8, zorder=3)
    ax.plot([np.median(values)] * 2, [y - 1.6 * height, y + 1.6 * height], color=INK, lw=2.4, zorder=4)


def plot_wall_script() -> Path:
    """The tests of simulation/magnetic_beam/contact.py from check_lumen_contact.py."""
    from check_lumen_contact import LAWS, NODES, SPACING, SURE, UNSURE, stored
    data = pickle.loads((FOLDER / "wall_script.pkl").read_bytes())
    fig, axes = plt.subplot_mosaic([[[["whole"], ["near"], ["push"]], [["nodes"], ["rigid"]]]], figsize=(18, 16), layout="constrained")

    shown = next(r for r in data["single"] if r["wall"] and (r["plan"], r["pose"]) == ("24 November", 138))
    _, _, C, R = stored(shown["plan"])
    few, many = shown["beams"][NODES[0]], shown["beams"][NODES[-1]]
    flat = lambda x: 1e3 * np.column_stack([few["nodes"][0, 0] - x[:, 0], x[:, 1] - few["nodes"][0, 1]])        # forward and lateral, mm
    fine = np.linspace(0, len(C) - 1, 40 * len(C))
    centre, radius = np.column_stack([np.interp(fine, range(len(C)), c) for c in flat(C).T]), 1e3 * np.interp(fine, range(len(C)), R)
    walls, line = outline(centre, radius), flat(few["line"])
    away = np.linalg.norm(line[:, None] - centre, axis=2)
    depth = away.min(axis=1) - radius[away.argmin(axis=1)] + 1.0           # of the surface of the beam in the wall
    worst = line[depth.argmax()]
    for ax in (axes["whole"], axes["near"]):
        ax.fill(*np.vstack([walls[0], walls[1][::-1]]).T, color="#EDF1F5", zorder=1)
        for side in walls:
            ax.plot(*side.T, color=INK, lw=2.2, zorder=6)
        for n, beam in ((NODES[-1], many), (NODES[0], few)):
            a, b = outline(flat(beam["line"]), 1.0)
            ax.fill(*np.vstack([a, b[::-1]]).T, color=NODE_COLOR[n], lw=0, zorder=4 if beam is many else 5, label=f"{n} nodes" + (", as in the plans" if beam is few else ""))
        ax.plot(*flat(few["nodes"]).T, "o", color="white", mec=NODE_COLOR[NODES[0]], mew=2.2, ms=9, zorder=7, label="the wall is felt only here")
        ax.set_aspect("equal")
        ax.set(xlabel="forward (mm)", ylabel="lateral (mm)")
        ax.grid(False)
    axes["whole"].set(xlim=(-4, 128), ylim=(-20, 82))
    axes["whole"].legend(loc="center right", fontsize=13)
    axes["near"].set(xlim=worst[0] + np.array([-17, 17]), ylim=worst[1] + np.array([-10, 10]))
    axes["near"].annotate(f"{depth.max():.1f} mm through the wall", worst, (0.05, 0.9), textcoords="axes fraction", fontsize=14, fontweight="bold",
                          arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6), zorder=8)
    axes["whole"].set_title(f"a  One catheter in the vessel of 24 November, {shown['length_mm']:.0f} mm inserted", fontsize=14)
    axes["near"].set_title("b  Close up: between two nodes, the beam goes through the wall", fontsize=14)

    ax, off = axes["nodes"], lambda r, n: 1e3 * np.linalg.norm(r["beams"][n]["tip"] - r["beams"][NODES[-1]]["tip"])
    for i, n in enumerate(NODES[:-1]):
        for wall, color in ((True, "#0B5FA5"), (False, "#E69F00")):
            values, y = [off(r, n) for r in data["single"] if r["wall"] == wall], i + (-0.2 if wall else 0.2)
            dots(ax, y, values, color, height=0.07)
            ax.annotate(f"{np.median(values):#.2g} mm", (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=12)
    ax.set_yticks(range(len(NODES) - 1), [f"{n} nodes" + ("\n(the plans)" if n == NODES[0] else "") for n in NODES[:-1]])
    ax.legend(handles=[Line2D([], [], color=c, marker="o", ls="", ms=8, label=w) for w, c in (("with the wall", "#0B5FA5"), ("without the wall", "#E69F00"))],
              loc="lower right", fontsize=12)
    ax.set(xlim=(0, None), ylim=(len(NODES) - 1.5, -0.5), xlabel=f"tip off by (mm), against {NODES[-1]} nodes; one mark per pose, line and number: median")
    ax.set_title(f"c  One catheter: {NODES[0]} nodes are too few for a long beam", fontsize=14)

    ax, point = axes["rigid"], np.mean([r["point_mm"] for r in data["rigid"]])
    rows = [("contact.py: wall checked\nevery %.1f mm" % point, 1, "#0B5FA5"), *((f"every {n * point:.1f} mm", n, "#0B5FA5") for n in SPACING if n > 1),
            ("sharper: smooth_eps = 1 µm", list(LAWS)[1], "#00795A"), ("springs, 60 N/m (the MPC)", list(LAWS)[2], "#00795A"), ("springs, 600 N/m", list(LAWS)[3], "#00795A")]
    for y, (_, key, color) in enumerate(rows):
        values = [r[key] for r in data["rigid"] if np.isfinite(r[key])]
        dots(ax, y, values, color, low=1e-3)
        ax.annotate(f"{np.median(values):#.2g} mm", (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=12)
    ax.set_yticks(range(len(rows)), [label for label, *_ in rows])
    ax.axhline(len(SPACING) - 0.5, color=GRID, lw=1.2)
    ax.set(xscale="log", xlim=(8e-4, 12), ylim=(len(rows) - 0.5, -0.5), xlabel="tip off by (mm), against a perfectly rigid wall; line and number: median")
    ax.set_xticks([1e-3, 1e-2, 0.1, 1, 10], ["≤ 0.001", "0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_title("d  Two catheters: the spacing matters, the law of the wall hardly", fontsize=14)

    ax = axes["push"]
    for known, color, label in ((SURE, "#0B5FA5", "beam and magnet known exactly"), (UNSURE, "#D55E00", "beam 10 % stiffer, magnet 10 % weaker,\nwith friction")):
        true, read = np.array([(r["true_mN"], r["read_mN"]) for r in data["measured"] if (r["camera"], r["known"]) == ("from above", known)]).T
        ax.plot(true, read, "o", color=color, ms=8, mec="white", mew=0.7, alpha=0.85, zorder=3,
                label=f"{label}: {100 * np.median(abs(read / true - 1)):.0f} % off (median)")
    end = 1.08 * max(max(r["true_mN"], r["read_mN"]) for r in data["measured"])
    ax.plot([0, end], [0, end], color=INK, lw=1.4, zorder=2)
    ax.set(xlim=(0, end), ylim=(0, end), xlabel="true push of the wall on the beam (mN)", ylabel="push read from\nthe image (mN)")
    ax.legend(loc="lower right", fontsize=12)
    ax.set_title("e  Measuring: the push read from the shape of the beam in the image", fontsize=14)
    for key in ("nodes", "rigid"):
        axes[key].grid(axis="y", visible=False)
    return save(fig, "wall_script")


def hardest_push(run, path) -> tuple[np.ndarray, np.ndarray, int]:
    """Points of the beam (mm) and the force of the wall on each (mN), at the stored shape with the hardest push; and which shape that is."""
    import dual_catheter_adaptive as ad
    from dual_catheter_head_map import AXES, to_local
    from dual_catheter_lumen_contact import LumenWalls
    walls, found, turn = LumenWalls(1e-3 * real_vessel(run, path), 1e-3 * run["truth"]["wall_mm"]), [], run["truth"]
    p0, R0 = ad.turned_start(np.radians(turn["turn_deg"]), 1e-3 * np.array(turn["shift_mm"]))
    for i, (u, beam) in enumerate(zip(run["u"], 1e-3 * np.array(run["beam_mm"]))):
        steps = np.linalg.norm(np.diff(beam, axis=0), axis=1)              # a segment that bends is a little longer than the way between its nodes
        bent = np.linalg.norm(np.reshape(u, (-1, 3))[:, 1:], axis=1)
        h = steps.copy()
        for _ in range(20):
            h = steps / np.cos(0.5 * h * bent) if ad.an.BEND_AT == 0.5 else steps
        L_outer = h[:N_OVERLAP].sum()
        shape = ad.an.Configuration(np.reshape(u, (-1, 3)), L_outer + h[N_OVERLAP:].sum(), L_outer, 1e3 * p0, np.zeros(3), p0, R0)
        points, along = ad.points_of(shape)
        along += np.r_[np.zeros(len(along) - 2), ad.an.OUTER.length_m, ad.an.INNER.length_m]
        found.append((1e3 * to_local(points), 1e3 * walls.push(points, along)[1] @ np.asarray(AXES).T, i))
    return max(found, key=lambda f: np.linalg.norm(f[1], axis=1).sum())


def real_vessel(run, path) -> np.ndarray:
    """Centre line of the vessel in which the beam really is, mm."""
    from dual_catheter_adaptive import vessel
    return 1e3 * vessel(path) + np.r_[0.0, run["truth"]["wall_shift_mm"]]


def cut_vessel(ax, line, radius, across, level) -> None:
    """The vessel within the limits of the axes, cut at one height (or one lateral place) `level`."""
    x, y = (np.linspace(*limits(), 400) for limits in (ax.get_xlim, ax.get_ylim))
    points = np.full((400, 400, 3), float(level))
    points[..., 0], points[..., across] = np.meshgrid(x, y)
    part = np.arange(0, len(line) - 1, 0.05)
    fine = np.column_stack([np.interp(part, range(len(line)), c) for c in line.T])
    distance = cKDTree(fine).query(points)[0]
    ax.contourf(x, y, distance, levels=[0.0, radius], colors=["#EDF1F5"], zorder=1)
    ax.contour(x, y, distance, levels=[radius], colors=[INK], linewidths=2.2, zorder=3)


def plot_contact() -> Path:
    """The closed loops of dual_catheter_lumen_contact.py, in walls that push back as in simulation/magnetic_beam/contact.py."""
    from dual_catheter_fast import TUBE_RADII_M
    from dual_catheter_lumen_contact import AHEAD, LEVELS as LEARNT
    runs = [json.loads(f.read_text()) for f in sorted((FOLDER / "contact").glob("*.json"))]
    poses = [p for d in json.loads((FOLDER / "contact_slopes.json").read_text()) for p in d["poses"]]
    fig, axes = plt.subplot_mosaic([["see0", "see1"], ["time0", "time1"], ["all", "ahead"]], figsize=(18, 19), height_ratios=(1.35, 0.75, 1), layout="constrained")
    levels, thick = ("none", "offset", "parameters + offset"), 1e3 * TUBE_RADII_M[0]
    for n, (name, across, x, y) in enumerate((("side branch", 1, (62, 122), (-38, 12)), ("S-bend", 1, (68, 128), (-29, 21)))):
        ax, below = axes[f"see{n}"], axes[f"time{n}"]
        mine = {d["level"]: d["run"] for d in runs if (d["path"], d["truth_name"], d["vessel_known"]) == (name, "all errors", True)}
        path, run = tip_paths()[name], mine["parameters + offset"]
        line, _ = path_points(path)
        view = lambda points: np.asarray(points)[..., [0, across]]
        points, push, i = hardest_push(run, path)
        size = np.linalg.norm(push, axis=1)
        ax.set_aspect("equal")
        ax.set(xlim=x, ylim=y, xlabel=AXIS_NAME[0], ylabel=f"{AXIS_NAME[across]}, seen {'from the side' if across == 2 else 'from above'}")
        cut_vessel(ax, real_vessel(run, path), run["truth"]["wall_mm"], across, points[size.argmax()][3 - across])
        sides = outline(view(np.vstack([run["beam_mm"][i], run["tip_mm"][48 * i]])), thick)
        ax.fill(*np.vstack([sides[0], sides[1][::-1]]).T, color=TUBE, lw=0, zorder=2)
        ax.plot(line[:, 0], line[:, across], color=BAND, lw=15, zorder=4, solid_capstyle="round")
        for level in levels:
            ax.plot(*view(mine[level]["tip_mm"]).T, color=LEVELS[level], lw=2.4, zorder=6)
            below.plot(mine[level]["error_mm"], color=LEVELS[level], lw=2.0, zorder=4)
        for point, force in zip(points[size > 0.02], push[size > 0.02]):
            way = view(force) / np.linalg.norm(view(force))
            ax.annotate("", view(point) - thick * way, view(point) - (thick + 0.12 * (x[1] - x[0])) * way,
                        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.8", color=PUSH, lw=3.2, shrinkA=0, shrinkB=0), zorder=8)
        ax.grid(False)
        ax.set_title(f"{'ab'[n]}  {name}: the real tip on its reference path; the wall pushes with {size.sum():.1f} mN", fontsize=14)
        touching = np.array(run["wall_mN"]) > 0.05
        below.fill_between(range(len(touching)), 0, 1, where=touching, transform=below.get_xaxis_transform(), color="#F9E6EE", lw=0, zorder=1)
        below.set(yscale="log", ylim=(0.02, 30), ylabel="tip error (mm)", xlabel="time (s)")
        below.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        seconds(below, len(touching) - 1)
        below.set_title(f"{'cd'[n]}  Tip error in {name}; shaded: the beam of the blue run touches the wall", fontsize=14)

    ax = axes["all"]
    for i, known in enumerate((False, True)):
        for j, level in enumerate(sorted(LEARNT, key=list(LEVELS).index)):
            values = [rms(d["run"]) for d in runs if d["level"] == level and d["vessel_known"] == known]
            y = i + 0.21 * (j - 1.5)
            dots(ax, y, values, LEVELS[level], height=0.05, low=0.06)
            ax.annotate(f"{np.median(values):.2f} mm", (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=12)
    ax.set_yticks((0, 1), ["vessel not in\nthe model", "vessel in\nthe model"])
    ax.set(xscale="log", xlim=(0.05, 40), ylim=(1.5, -0.5), xlabel="tip error while moving (mm, rms); one mark per path, line and number: median")
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.axhline(0.5, color=GRID, lw=1.2)
    ax.grid(axis="y", visible=False)
    ax.set_title("e  All 20 paths with contact.py as the wall", fontsize=14)

    ax = axes["ahead"]
    for (what, label), color in zip((("no vessel", "no contact in the equations"), ("vessel of the image", "contact, with the vessel as on the image"),
                                     ("true vessel", "contact, with the true vessel")), ("#D55E00", "#0B5FA5", "#00795A")):
        here = [p[what] for p in poses if what in p]
        ahead = np.array([h["ahead_mm"] for h in here], float)
        ax.fill_between(AHEAD, *np.nanquantile(ahead, (0.25, 0.75), axis=0), color=color, alpha=0.15, lw=0)
        ax.plot(AHEAD, np.nanmedian(ahead, axis=0), "o-", color=color, lw=2.4, ms=8, mec="white",
                label=f"{label}: Jacobian {100 * np.median([h['jacobian'] for h in here]):.0f} % off")
    ax.set(xscale="log", yscale="log", ylim=(0.005, 5), xlabel="seconds ahead", ylabel="error of the predicted tip (mm), with an offset")
    ax.set_xticks(AHEAD, [f"{0.1 * n:.1f}" for n in AHEAD])
    ax.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.legend(loc="upper left", fontsize=12)
    ax.set_title(f"f  Predicting the tip in contact ({len(poses)} poses; median and middle half)", fontsize=14)
    handles = [Line2D([], [], color=BAND, lw=13, label="reference path of the tip"), *(Line2D([], [], color=LEVELS[k], lw=2.6, label=f"real tip, {LEVEL_NAME[k]}") for k in levels),
               Line2D([], [], color=LEVELS["offset + dJ"], marker="o", ls="", ms=8, label=LEVEL_NAME["offset + dJ"] + " (only in e)"),
               Line2D([], [], color=TUBE, lw=9, label="inner catheter at the hardest push"),
               Line2D([], [], color=PUSH, marker=r"$\rightarrow$", ls="", ms=22, label="where the wall pushes")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=13)
    return save(fig, "contact")


FIGURES = {"paths": [plot_paths, plot_random_paths], "tracking": [plot_tracking], "catheters": [plot_catheters, plot_tip_magnets],
           "predictions": [plot_every_prediction], "driven": [partial(plot_driven, name) for name in ("down", "side branch", "S-bend")], "snaps": [plot_snaps],
           "controllers": [plot_controllers], "adaptation": [plot_adaptation], "wall_script": [plot_wall_script], "contact": [plot_contact]}


def main() -> None:
    for name in sys.argv[1:] or FIGURES:
        for draw in FIGURES[name]:
            try:
                print(draw())
            except FileNotFoundError as missing:
                print(f"{name}: left out, the setting {SETTING} has no {missing.filename}")


if __name__ == "__main__":
    main()
