"""Figures for dual_catheter_multibranch_mpc.py, from its saved results.

Colour is the solution (pink: repel from the same side, green: attract from the other side); solid lines are with the
patient's head, dashed lines without it.

Run: python3 plot_dual_catheter_multibranch.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

import dual_catheter_head_map as hm
from dual_catheter_multibranch_mpc import MIN_RATIO
from plot_dual_catheter_modes import GRID, INK, INNER, MUTED, N_OVERLAP, OUTER, RUNS_DIR, boxed, draw_beam

FOLDER = RUNS_DIR / "multibranch"
MODE_COLOR = {"repel": "#CC79A7", "attract": "#009E73", None: "#3D3D3D"}
MODE_NAME = {"repel": "repel, same side", "attract": "attract, other side"}
ENERGY_COLOR = ["#0072B2", "#D55E00", "#56B4E9", "#E69F00", "#8A8A8A"]             # blue: inner catheter, orange: outer
ENERGY_NAME = ["Bending of the inner catheter", "Bending of the outer catheter", "Inner tip magnet in the field",
               "Outer tip magnet in the field", "Between the two tip magnets"]
ALIGNMENT = LinearSegmentedColormap.from_list("alignment", ["#B0478A", "#D9A3C4", "#BDBDBD", "#7CC4AC", "#00795A"])
STIFF = LinearSegmentedColormap.from_list("stiff", ["#EFEFEF", "#1A1A1A"])
SKIN = "#E3C9B3"


def load():
    data = json.loads((FOLDER / "multibranch.json").read_text())
    for log in data["runs"].values():
        for key in ("z", "magnet_mm", "dipole", "beam_mm", "tip_mm", "error_mm", "k", "alignment", "energy_uJ", "total_uJ",
                    "stiffness_parts", "skin_mm", "stiffness_ratio"):
            log[key] = np.array(log[key])
    runs = data["runs"]
    pick = lambda head, mode: next(log for name, log in runs.items() if log["head"] == head and log["mode"][-1] == mode
                                   and "fast" not in name)
    data["cases"] = {(head, mode): pick(head, mode) for head in (True, False) for mode in ("repel", "attract")}
    return data


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def head_section(data, axes=(0, 1), extra=0.0):
    """Outline of the head, grown by `extra`, where it is widest: axes (0, 1) seen from above, (1, 2) from the front."""
    c, a = np.array(data["head"]["centre_mm"]), np.array(data["head"]["semi_axes_mm"])
    t = np.linspace(0, 2 * np.pi, 241)
    outline = np.column_stack([a[axes[0]] * np.cos(t), a[axes[1]] * np.sin(t)])
    normal = outline / a[list(axes)] ** 2
    return c[list(axes)] + outline + extra * normal / np.linalg.norm(normal, axis=1)[:, None]


def cylinder(ax, position, dipole, color, radius=15.0, half=15.0):
    """The external magnet, 30 mm long and 30 mm wide."""
    across = np.linalg.svd(dipole[None])[2][1:]
    t = np.linspace(0, 2 * np.pi, 25)
    ring = radius * (np.cos(t)[:, None] * across[0] + np.sin(t)[:, None] * across[1])
    ends = [position + s * half * dipole + ring for s in (-1, 1)]
    ax.plot_surface(*np.stack(ends, axis=0).transpose(2, 0, 1), color=color, alpha=0.35, lw=0, shade=False)
    for end in ends:
        ax.plot(*end.T, color=color, lw=1.0)


def spread(levels, gap):
    """Moves label positions apart until none are closer than `gap`; the order stays."""
    order, out = np.argsort(levels), np.sort(np.array(levels, float))
    for _ in range(300):
        for i in range(1, len(out)):
            overlap = gap - (out[i] - out[i - 1])
            if overlap > 0:
                out[i - 1:i + 1] += [-overlap / 2, overlap / 2]
    placed = np.empty(len(out))
    placed[order] = out
    return placed


def case_style(case):
    head, mode = case
    return dict(color=MODE_COLOR[mode], lw=2.3, ls="-" if head else (0, (4, 1.6)))


def case_legend(fig, y=1.0, extra=()):
    handles = [Line2D([], [], color=MODE_COLOR[mode], lw=3, label=MODE_NAME[mode]) for mode in ("repel", "attract")]
    handles += [Line2D([], [], color=MUTED, lw=2.3, label="with the head"),
                Line2D([], [], color=MUTED, lw=2.3, ls=(0, (4, 1.6)), label="without a head"), *extra]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(handles), fontsize=11.5, handlelength=2.8)


def lines(ax, data, value, title, ylabel="", log=False):
    """One line per case over the MPC steps."""
    for case, run in data["cases"].items():
        ax.plot(value(run), **case_style(case))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    steps = data["cases"][True, "attract"]["path_steps"]
    ax.axvline(steps, color=MUTED, lw=1.0, ls=":")
    ax.set_xlim(0, len(data["cases"][True, "attract"]["k"]) - 1)
    ax.set_xticks(range(0, 241, 48))


def end_values(ax, data, value):
    """The last value of every case, beside its line."""
    (low, high), n = ax.get_ylim(), ax.get_xlim()[1]
    last = [float(value(run)[-1]) for run in data["cases"].values()]
    levels = spread(last, 0.062 * (high - low))
    for case, v, level in zip(data["cases"], last, levels + max(0.0, low + 0.03 * (high - low) - levels.min())):
        ax.plot([n, 1.03 * n, 1.06 * n], [v, level, level], clip_on=False, **{**case_style(case), "lw": 1.4})
        ax.annotate(f"{v:.1f}".replace("-", "−"), (1.075 * n, level), va="center", fontsize=10.5, annotation_clip=False)
    ax.set(xlim=(0, n), ylim=(low, high))


def save(fig, name) -> Path:
    path = FOLDER / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_trajectories(data) -> Path:
    """The magnet's path in 3D for both solutions, with the head and without it."""
    fig = plt.figure(figsize=(17.5, 14.6))
    c, a = np.array(data["head"]["centre_mm"]), np.array(data["head"]["semi_axes_mm"])
    round_, up = np.meshgrid(np.linspace(0, 2 * np.pi, 73), np.linspace(0, np.pi / 2, 25))
    skin = [c[0] + a[0] * np.cos(up) * np.cos(round_), c[1] + a[1] * np.cos(up) * np.sin(round_), c[2] + a[2] * np.sin(up)]
    for i, (case, run) in enumerate(data["cases"].items()):
        head, mode = case
        ax = fig.add_axes([0.05 + 0.475 * (i % 2), 0.48 - 0.49 * (i // 2), 0.45, 0.45], projection="3d", computed_zorder=False)
        if head:
            ax.plot_surface(*skin, color=SKIN, alpha=0.38, lw=0, rstride=1, cstride=1, zorder=2)
        for level in (0, 8, 16):                                           # a few outlines, dotted where there is no head
            ax.plot(*[s[level] for s in skin], color="#A98467", lw=1.0, ls="-" if head else ":", zorder=2)
        for column in (0, 18):
            ax.plot(*[np.r_[s[:, column], s[::-1, column + 36]] for s in skin], color="#A98467", lw=1.0, ls="-" if head else ":", zorder=2)
        path, dipole, last = run["magnet_mm"], run["dipole"], len(run["k"]) - 1
        ax.plot(*path[:, :2].T, 0, color="#B8B8B8", lw=1.2, zorder=1)
        ax.plot(*path.T, color=INK, lw=1.8, zorder=5)
        travelled = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1) + 22 * np.linalg.norm(np.diff(dipole, axis=0), axis=1))]
        marks = np.searchsorted(travelled, np.linspace(0, travelled[-1], 11 if mode == "attract" else 6))
        for j in np.unique(np.minimum(marks, last)):
            color = ALIGNMENT((run["alignment"][j] + 1) / 2)
            ax.plot(*np.column_stack([path[j], path[j] * [1, 1, 0]]), color="#B8B8B8", lw=0.9, zorder=1)
            ax.quiver(*(path[j] - 17 * dipole[j]), *(34 * dipole[j]), color=color, lw=2.6, arrow_length_ratio=0.34, zorder=6)
        for j, name in ((0, "start"), (last, "end")):
            cylinder(ax, path[j], dipole[j], ALIGNMENT((run["alignment"][j] + 1) / 2))
        for j, alpha in ((0, 0.3), (last, 1.0)):
            nodes = run["beam_mm"][j] if run["beam_mm"].ndim == 3 else run["beam_mm"]
            ax.plot(*nodes[:N_OVERLAP + 1].T, color=OUTER, lw=4.5, alpha=alpha, solid_capstyle="butt", zorder=4)
            ax.plot(*nodes[N_OVERLAP:].T, color=INNER, lw=2.6, alpha=alpha, zorder=4)
        ax.scatter(0, 0, 0, marker="s", color=INK, s=32, zorder=4)
        ax.text(*(path[0] + [0, 24 if mode == "attract" or head else 26, 10]), "start", fontsize=11.5, zorder=9, ha="center", **BOX)
        ax.text(*(path[last] + ([0, -30, 6] if mode == "attract" else [-36, 0, 18])), "end", fontsize=11.5, fontweight="bold",
                zorder=9, ha="center", **BOX)
        ax.set(xlim=(0, 240), ylim=(-115, 125), zlim=(0, 125), xlabel="forward (mm)", ylabel="lateral (mm)")
        ax.text2D(-0.125, 0.43, "up (mm)", transform=ax.transAxes, rotation=90, va="center")
        ax.set_xticks([0, 100, 200])
        ax.set_yticks([-100, 0, 100])
        ax.set_zticks([0, 50, 100])
        ax.set_box_aspect((240, 240, 125), zoom=1.18)
        ax.view_init(27, 24)
        k = run["k"]
        ax.text2D(0.03, 1.02, f"{'With the head' if head else 'Without a head'}: {MODE_NAME[mode]}", transform=ax.transAxes,
                  fontsize=15, fontweight="bold")
        ax.text2D(0.03, 0.965, f"tip stiffness {k[0]:.3f} → {k[-1]:.3f} N/m, lowest {k.min():.3f}; magnet up to "
                  f"{path[:, 2].max():.0f} mm above the catheters", transform=ax.transAxes, fontsize=12, color=MUTED)
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=ALIGNMENT, norm=plt.Normalize(-1, 1)), cax=fig.add_axes([1.01, 0.33, 0.011, 0.3]),
                       ticks=[-1, 0, 1])
    bar.ax.set_yticklabels(["−1 repelled", "0 torque", "+1 attracted"], fontsize=11.5)
    bar.set_label("dipole arrows: alignment of the inner tip magnet with the field", fontsize=11.5)
    bar.outline.set_visible(False)
    handles = [Line2D([], [], color=INK, lw=1.8, label="path of the external magnet"), Line2D([], [], color=OUTER, lw=4.5, label="outer catheter"),
               Line2D([], [], color=INNER, lw=2.6, label="inner catheter"), Line2D([], [], color="#B8B8B8", lw=1.2, label="path projected onto the catheter plane")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=4, fontsize=12)
    return save(fig, "trajectories_3d")


BOX = dict(bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def plot_views(data) -> Path:
    """The same paths from the front and from above."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.2), width_ratios=[1, 1.08], layout="constrained")
    for row, head in zip(axes, (True, False)):
        for ax, dims, names in zip(row, ((1, 2), (0, 1)), (("lateral (mm)", "up (mm)"), ("forward (mm)", "lateral (mm)"))):
            outline = head_section(data, dims)
            if head:
                ax.fill(*outline.T, color=SKIN, alpha=0.45, lw=0, zorder=0)
                ax.plot(*head_section(data, dims, data["head"]["clearance_mm"]).T, color=MUTED, lw=1.0, ls=(0, (5, 4)), zorder=1)
            else:
                ax.plot(*outline.T, color="#A98467", lw=1.0, ls=":", zorder=0)
            if dims == (0, 1):
                t = np.linspace(-np.pi / 2, np.pi / 2, 200)
                ax.plot(150 * np.cos(t), 150 * np.sin(t), color=MUTED, lw=1.0, ls=(0, (1, 2)), zorder=1)
                ax.annotate("150 mm from the\ninsertion point", (30, 120), fontsize=9.5, color=MUTED, ha="center")
                ax.plot(0, 0, "s", color=INK, ms=6, zorder=5)
            for mode in ("repel", "attract"):
                run = data["cases"][head, mode]
                path, dipole, last = run["magnet_mm"][:, dims], run["dipole"][:, dims], len(run["k"]) - 1
                ax.plot(*path.T, color=MODE_COLOR[mode], lw=2.0, zorder=3)
                full, turn = run["magnet_mm"], np.linalg.norm(np.diff(run["dipole"], axis=0), axis=1)
                travelled = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1) + 22 * turn)]
                for j in np.unique(np.minimum(np.searchsorted(travelled, np.linspace(0, travelled[-1], 10 if mode == "attract" else 5)), last)):
                    ax.annotate("", path[j] + 13 * dipole[j], path[j] - 13 * dipole[j], zorder=6,
                                arrowprops=dict(arrowstyle="-|>", color=MODE_COLOR[mode], lw=2.2, mutation_scale=13, shrinkA=0, shrinkB=0))
                nodes = run["beam_mm"][-1] if run["beam_mm"].ndim == 3 else run["beam_mm"]
                if dims == (0, 1):
                    draw_beam(ax, nodes[:, :2])
                else:
                    ax.plot(*run["tip_mm"][-1][[1, 2]], "o", color=INNER, ms=9, mec="white", mew=1.5, zorder=5)
                offset = {("repel", (1, 2)): (14, -20), ("attract", (1, 2)): (-8, -20), ("repel", (0, 1)): (-32, 14) if head else (-52, -16),
                          ("attract", (0, 1)): (38, -20) if head else (76, 2)}[mode, dims]
                ax.annotate(f"{mode}\n{run['k'][-1]:.3f} N/m", path[last] + offset, ha="center", **boxed(fontsize=11, fontweight="bold"))
            start = data["cases"][head, "repel"]["magnet_mm"][0][list(dims)]
            ax.plot(*start, "o", color=INK, ms=7, zorder=7)
            ax.annotate("start", start + ((-22, 5) if dims == (1, 2) else (14, 8)), **boxed(fontsize=11))
            ax.set_aspect("equal", anchor="N")
            ax.set_xlabel(names[0])
            ax.set_ylabel(names[1])
            ax.set_xlim(*((-135, 150) if dims == (1, 2) else (-12, 250)))
            ax.set_ylim(*((-40, 135) if dims == (1, 2) else (-122, 138)))
            if head and dims == (1, 2):
                ax.annotate("outline where the head\nis widest; the magnet\ncrosses further forward,\nwhere the head is lower", (8, 32), fontsize=10, color=MUTED, ha="center")
            view = "from the front" if dims == (1, 2) else "from above"
            ax.set_title(f"{'With the head' if head else 'Without a head'}, seen {view}")
    return save(fig, "views")


def plot_stability(data) -> Path:
    fig = plt.figure(figsize=(18.5, 11.6))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.3, wspace=0.27, top=0.9)
    ax = fig.add_subplot(grid[0, :])
    lines(ax, data, lambda r: r["k"], "Tip stiffness in its weakest direction (0 = snaps)", "tip stiffness (N/m, log scale)", log=True)
    ends = [(case, run["k"][-1]) for case, run in data["cases"].items()]
    n = len(data["cases"][True, "attract"]["k"]) - 1
    for (case, k), level in zip(ends, spread([np.log10(k) for _, k in ends], 0.1)):
        ax.plot([n + 1, n + 5], [k, 10**level], color=MUTED, lw=0.8, clip_on=False)
        ax.annotate(f"{case[1]}, {'head' if case[0] else 'no head'}: {k:.3f}", (n + 6, 10**level), va="center", fontsize=11, annotation_clip=False)
    ax.set_xlim(0, n * 1.2)
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.set_ylim(0.0125, 0.7)
    ax.set_xlabel("MPC step (0.1 s)")
    ax.annotate("tip has arrived", (n * 0.804, 0.0135), fontsize=10, color=MUTED)
    clearance = data["head"]["clearance_mm"]
    panels = [("Alignment of the inner tip", "−1 repelled … +1 attracted", lambda r: r["alignment"], None),
              ("Stiffness ratio of the whole beam", "1 = no magnets, 0 = snaps", lambda r: r["stiffness_ratio"], (MIN_RATIO, "limit")),
              ("Magnet to the inner tip", "mm", lambda r: np.linalg.norm(r["magnet_mm"] - r["tip_mm"], axis=1), None),
              ("Magnet to the skin", "mm, below 0 = inside the head", lambda r: r["skin_mm"], (clearance, "closest allowed with the head"))]
    for i, (title, ylabel, value, limit) in enumerate(panels):
        ax = fig.add_subplot(grid[1, i])
        lines(ax, data, value, title, ylabel)
        ax.set_xlabel("MPC step (0.1 s)")
        if i != 2:
            ax.axhline(0, color=INK, lw=0.9)
        if limit:
            ax.axhline(limit[0], color=MUTED, lw=1.0, ls=(0, (5, 4)))
            ax.annotate(limit[1], (236, limit[0]), xytext=(0, 3), textcoords="offset points", ha="right", va="bottom", fontsize=10, color=MUTED)
        if i == 1:
            ax.set_ylim(0, 1.05)
    worst = max(run["error_mm"].max() for run in data["cases"].values())
    fig.axes[0].text(0.0, 1.005, f"all four hold the tip within {np.ceil(100 * worst) / 100:.2f} mm of its path", transform=fig.axes[0].transAxes,
                     fontsize=11.5, color=MUTED, va="bottom")
    fig.axes[0].set_title(fig.axes[0].get_title(loc="left"), pad=24)
    case_legend(fig, 1.0)
    return save(fig, "stability")


def plot_energies(data) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), sharex=True)
    panels = [("Total energy", lambda r: r["total_uJ"])] + [(name, lambda r, c=c: r["energy_uJ"][:, c]) for c, name in enumerate(ENERGY_NAME)]
    for ax, (title, value) in zip(axes.flat, panels):
        lines(ax, data, value, title, "µJ")
        ax.axhline(0, color=INK, lw=0.9)
        end_values(ax, data, value)
    for ax in axes[1]:
        ax.set_xlabel("MPC step (0.1 s)")
    axes[1, 2].annotate("the outer tip is right\nbehind the inner one,\nwhich stiffens it", (62, 0.8 * axes[1, 2].get_ylim()[1]),
                        fontsize=10, color=MUTED, va="center")
    case_legend(fig, 0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2, w_pad=2.0)
    return save(fig, "energies")


def plot_end_poses(data) -> Path:
    """What holds the tip at the start and at the four end poses: each energy's share of the stiffness, and the energy wells."""
    runs, wells = data["runs"], data["wells"]
    name_of = {id(log): name for name, log in runs.items()}
    cases = [("Start", data["cases"][True, "repel"], 0, None)] + [
        (f"{mode.capitalize()}, {'head' if head else 'no head'}", run, -1, mode) for (head, mode), run in data["cases"].items()]
    fig, axes = plt.subplots(2, 5, figsize=(20, 10.6), height_ratios=[0.8, 1])
    for i, (title, run, j, mode) in enumerate(cases):
        ax, parts = axes[0, i], 1e3 * run["stiffness_parts"][j]
        y = np.arange(5)[::-1]
        ax.barh(y, parts, color=ENERGY_COLOR, height=0.62)
        ax.axvline(0, color=INK, lw=0.9)
        reach = np.abs(parts).max()
        for level, value in zip(y, parts):
            ax.annotate(f"{value:+.1f}".replace("-", "−") if abs(value) >= 0.05 else "0", (value + np.copysign(0.05 * reach, value), level), va="center", ha="left" if value >= 0 else "right", fontsize=10.5)
        ax.set_xlim(min(parts.min(), 0) - 0.55 * reach, max(parts.max(), 0) + 0.55 * reach)
        ax.set_yticks(y, [name.replace(" of the ", ",\n").replace(" in the field", "").replace("Between the two", "between the\ntwo").lower() for name in ENERGY_NAME] if i == 0 else [])
        ax.tick_params(axis="y", length=0, labelsize=10.5, labelcolor=INK)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, pad=26)
        ax.text(0, 1.03, f"sum = tip stiffness {1e3 * run['k'][j]:.1f} mN/m", transform=ax.transAxes, fontsize=11, color=MUTED)
        ax.set_xlabel("share of the tip stiffness (mN/m)")
        ax, well = axes[1, i], wells[name_of[id(run)]]["start" if j == 0 else "end"]
        push, energy = np.array(well["push_mm"]), np.array(well["energy_uJ"])
        for c in range(5):
            ax.plot(push, energy[:, c], color=ENERGY_COLOR[c], lw=2.0)
        ax.plot(push, energy.sum(axis=1), color=INK, lw=3.2)
        ax.plot(0, 0, "o", color=INK, ms=7, mec="white", mew=1.4, zorder=5)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-12, 12)
        ax.set_ylim(-4.5, 9)
        ax.set_xlabel("tip pushed along its weakest direction (mm)")
        if i == 0:
            ax.set_ylabel("energy against the stable shape (µJ)")
    handles = [Line2D([], [], color=INK, lw=3.2, label="Total")] + [Line2D([], [], color=c, lw=3, label=n) for c, n in zip(ENERGY_COLOR, ENERGY_NAME)]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=11.5, bbox_to_anchor=(0.5, -0.035))
    fig.tight_layout(h_pad=2.5, w_pad=1.6)
    return save(fig, "end_poses")


def plot_actuation(data) -> Path:
    fig = plt.figure(figsize=(18, 13.4))
    rows = fig.add_gridspec(3, 1, hspace=0.38, height_ratios=[1, 1, 0.85], top=0.94)
    heading = lambda r: np.degrees(np.unwrap(np.arctan2(r["dipole"][:, 1], r["dipole"][:, 0])))
    panels = [[("Magnet forward (mm)", lambda r: r["magnet_mm"][:, 0]), ("Magnet lateral (mm)", lambda r: r["magnet_mm"][:, 1]),
               ("Magnet up (mm)", lambda r: r["magnet_mm"][:, 2]), ("Dipole heading from forward (deg)", heading)],
              [("Dipole tilt upwards (deg)", lambda r: np.degrees(np.arcsin(np.clip(r["dipole"][:, 2], -1, 1)))),
               ("Inner catheter length (mm)", lambda r: 1e3 * r["z"][:, 6]), ("Outer catheter length (mm)", lambda r: 1e3 * r["z"][:, 7]),
               ("Magnet speed (mm per step)", lambda r: np.linalg.norm(np.diff(r["magnet_mm"], axis=0), axis=1))],
              [(f"Joint {j + 1} (deg)", lambda r, j=j: np.degrees(r["z"][:, j])) for j in range(6)]]
    for row, group in zip(rows, panels):
        cells = row.subgridspec(1, len(group), wspace=0.24 if len(group) == 4 else 0.34)
        for cell, (title, value) in zip(cells, group):
            ax = fig.add_subplot(cell)
            lines(ax, data, value, title)
            ax.set_xlabel("MPC step")
            if len(group) == 6:
                ax.set_xticks(range(0, 241, 96))
    case_legend(fig, 0.99)
    return save(fig, "actuation")


def plot_choice(data) -> Path:
    """Which solution the MPC picks, and why an MPC without branches does not find it."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.6), width_ratios=[1.25, 1, 1.05], layout="constrained")
    ax, m = axes[0], np.load(FOLDER / "map_head.npz")

    def unrolled(points):
        """Angle round the head (0 at the starting side, 90 on top, 180 at the other side), and forward position."""
        angle = np.degrees(np.arctan2(points[..., 2], points[..., 1]))
        return np.where(angle < -90, angle + 360, angle), points[..., 0]

    # Best stiffness at each magnet position of the map, drawn as the cell of the grid around it.
    index = {tuple(np.round(p, 7)): key for key, p in hm.GRIDS["head"].items()}
    best = np.full((hm.N_ROUND, 2 * hm.N_ALONG + 1), np.nan)
    end = np.abs(m["tip"] - 1e-3 * data["paths"]["slow"]["lateral_mm"][-1]) < 1e-6
    for position, k in zip(m["position"][end], m["k"][end]):
        i, j = index[tuple(np.round(position, 7))]
        best[i, j + hm.N_ALONG] = np.nanmax([best[i, j + hm.N_ALONG], k])
    corners = 1e3 * np.array([[hm.HEAD.surface(hm.grid_normal(i - 0.5, j - hm.N_ALONG - 0.5)) for j in range(best.shape[1] + 1)] for i in range(hm.N_ROUND + 1)])
    dots = ax.pcolormesh(*unrolled(corners), best, cmap=STIFF, norm=LogNorm(0.005, 0.055), zorder=1)
    for mode in ("repel", "attract"):
        px, py = unrolled(data["cases"][True, mode]["magnet_mm"])
        ax.plot(px, py, color="white", lw=5.5, zorder=3)
        ax.plot(px, py, color=MODE_COLOR[mode], lw=3, zorder=4)
        ax.plot(px[-1], py[-1], "o", color=MODE_COLOR[mode], ms=12, mec="white", mew=2, zorder=5, clip_on=False)
        ax.annotate(mode, (px[-1] + (6 if mode == "repel" else -6), py[-1] - (2 if mode == "repel" else 9)), ha="left" if mode == "repel" else "right",
                    **boxed(fontsize=11, fontweight="bold"))
    ax.plot(px[0], py[0], "o", color=INK, ms=10, mec="white", mew=2, zorder=6, clip_on=False)
    ax.annotate("start", (px[0] + 6, py[0] + 7), **boxed(fontsize=11))
    ax.set(xlim=(-3, 183), ylim=(105, 236))
    ax.set_xticks([0, 45, 90, 135, 180], ["starting\nside", "45°", "top of\nthe head", "135°", "other\nside"])
    ax.set_ylabel("magnet forward (mm)")
    bar = fig.colorbar(dots, ax=ax, shrink=0.75, pad=0.02, ticks=[0.005, 0.01, 0.02, 0.05])
    bar.ax.set_yticklabels(["0.005", "0.01", "0.02", "0.05"])
    bar.ax.minorticks_off()
    bar.set_label("best tip stiffness, tip at its end point (N/m)")
    bar.outline.set_visible(False)
    ax.grid(False)
    ax.set_title("The head unrolled: the stiff poses are on the other side")

    ax = axes[1]
    for mode, costs in data["cost_by_path_steps"].items():
        points = sorted((int(t), v) for t, v in costs.items() if v is not None and np.isfinite(v))
        ax.plot(*np.array(points).T, "o-", color=MODE_COLOR[mode], lw=2.3, ms=8, mec="white", mew=1.5)
        ax.annotate(mode, (150, np.interp(150, *np.array(points).T) + (0.3 if mode == "repel" else -0.35)), ha="right" if mode == "repel" else "left",
                    **boxed(fontsize=11.5, fontweight="bold"))
    ax.annotate("in 48 steps the magnet\ncannot get round the head", (46, 3.1), fontsize=10, color=MUTED, va="center")
    ax.set_ylim(2.9, None)
    ax.set_xlabel("time for the tip to arrive (MPC steps of 0.1 s)")
    ax.set_ylabel("cost of the converged plan")
    ax.set_xticks([48, 80, 112, 144, 192])
    ax.set_title("With enough time, going round wins")

    ax = axes[2]
    runs = data["runs"]
    for name, color, ls in (("Head, plain MPC", MODE_COLOR[None], "-"), ("No head, plain MPC", MODE_COLOR[None], (0, (4, 1.6)))):
        ax.plot(runs[name]["k"], color=color, lw=2.3, ls=ls, zorder=4)
    for head in (True, False):
        ax.plot(data["cases"][head, "attract"]["k"], **case_style((head, "attract")))
    lost = lambda name: ", loses the path" if max(runs[name]["error_mm"]) > 1.0 else ""
    for value, text in ((runs["Head, plain MPC"]["k"][-1], "6 steps ahead, head" + lost("Head, plain MPC")),
                        (runs["No head, plain MPC"]["k"][-1], "6 steps ahead, no head" + lost("No head, plain MPC")),
                        (data["cases"][True, "attract"]["k"][-1], "with branches, head"), (data["cases"][False, "attract"]["k"][-1], "with branches, no head")):
        under = text.startswith("6 steps ahead, head")                     # the line of the MPC with branches is close above it
        ax.annotate(text, (238, value / 1.1 if under else value * 1.1), ha="right", va="top" if under else "bottom", **boxed(fontsize=10.5))
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.set_ylim(0.0125, 0.8)
    ax.set_xlim(0, 240)
    ax.set_xticks(range(0, 241, 48))
    ax.set_xlabel("MPC step (0.1 s)")
    ax.set_ylabel("tip stiffness (N/m, log scale)")
    ax.set_title("A short-sighted MPC does not find the firm pose")
    return save(fig, "choice")


if __name__ == "__main__":
    results = load()
    for plot in (plot_trajectories, plot_views, plot_stability, plot_energies, plot_end_poses, plot_actuation, plot_choice):
        print(plot(results))
