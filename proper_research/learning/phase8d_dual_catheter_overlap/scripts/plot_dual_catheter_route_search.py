"""Figures for ROUTE_FINDING_AND_GAPS.md: the two ways to hold the tip (setting 30mm_weightless), and the distance to a snap (50mm).

Run, after dual_catheter_two_sheets.py and dual_catheter_snap_margin.py:  python3 plot_dual_catheter_route_search.py [ways] [margin]
"""
from __future__ import annotations

import json
import sys

import numpy as np

import dual_catheter_paths as paths
from dual_catheter_head_map import to_local
from dual_catheter_multisolution_study import FOLDER
from dual_catheter_two_sheets import PLACES, NaturalShape, within_limits
from plot_dual_catheter_modes import INK, MUTED
from plot_dual_catheter_multisolution import SKIN, plt, save

PUSH, PULL = "#D55E00", "#0B5FA5"


def both_ways(natural, place, target) -> bool:
    """Can the magnet both pull and push from this place, with two different directions of its dipole?"""
    pull, push = natural.poses(place, target)
    return pull is not None and push is not None and pull[0] @ push[0] < np.cos(np.radians(10))


def plot_two_ways():
    """Why there are two ways to hold the tip at most, how fast they are found, and where a run changes from one to the other."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.07, wspace=0.20, hspace=0.34)
    scene, circle, tries, change = axes.flat

    # a, b: one place of the magnet in the mid plane, where the picture is flat, and from which it can both pull and push
    middle = sorted(PLACES[abs(PLACES[:, 1]) < 1e-6], key=lambda place: np.linalg.norm(place - [0.159, 0.0, 0.107]))
    both = ((place, target, outer, natural) for target in np.array([[0.1065, 0.0, -0.0075], [0.105, 0.0, 0.001], [0.108, 0.0, -0.015]]) for outer in (0.050, 0.060, 0.070, 0.040)
            for natural in [NaturalShape(target, outer)] for place in middle if both_ways(natural, place, target))
    found = next(both, None)
    if found is None:
        plt.close(fig)
        return "ways: left out, no place in the mid plane both pulls and pushes in this setting"
    place, target, outer, natural = found
    d, share, _, _ = natural.two_ways(place)
    ways = [(color, name, pose, paths.fast.solve(paths.MODEL, pose[2].theta, pose[2].u)) for color, name, pose in
            zip((PULL, PUSH), ("pulls", "pushes"), natural.poses(place, target))]
    around = np.linspace(0, 2 * np.pi, 200)
    scene.fill(100 + 110 * np.cos(around), 97 * np.sin(around), color=SKIN, alpha=0.45, lw=0)
    scene.plot(0, 0, "s", color=INK, ms=7)
    for color, name, pose, shape in ways:
        nodes, tip = 1e3 * to_local(shape.nodes), 1e3 * place
        scene.plot(nodes[:, 0], nodes[:, 2], color=color, lw=3 if name == "pulls" else 1.6, zorder=3 if name == "pulls" else 4)
        scene.annotate("", tip[[0, 2]] + 34 * pose[0][[0, 2]], tip[[0, 2]] - 34 * pose[0][[0, 2]], arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.8", color=color, lw=3), zorder=5)
    scene.plot(*tip[[0, 2]], "o", color=INK, ms=8, zorder=6)
    scene.plot(1e3 * target[0], 1e3 * target[2], "o", color="white", mec=INK, mew=1.8, ms=9, zorder=6)
    scene.annotate("the same tip position", 1e3 * target[[0, 2]], (118, -34), arrowprops=dict(arrowstyle="-", color=MUTED), fontsize=10.5, va="center")
    scene.annotate("the same place\nof the magnet", tip[[0, 2]], (62, 134), arrowprops=dict(arrowstyle="-", color=MUTED), fontsize=10.5, va="center", ha="center")
    for (color, name, pose, shape), (x, y) in zip(ways, ((200, 144), (200, 130))):
        scene.plot(x - 6, y, "s", color=color, ms=8)
        scene.text(x, y, f"{name}: k = {1e3 * shape.tip_stiffness:.1f} mN/m", va="center", fontsize=10.5)
    scene.set(aspect="equal", xlim=(-14, 290), ylim=(-70, 152), xlabel="forward (mm)", ylabel="up (mm)", title="a  One place, two directions of the dipole")

    circle.plot(np.cos(around), np.sin(around), color=MUTED, lw=1.6)
    points = d[0][:, [0, 2]]
    line = points[0] + np.linspace(-0.28, 1.28, 2)[:, None] * (points[1] - points[0])
    circle.plot(*line.T, color=INK, lw=1.8, zorder=2)
    foot = points.mean(axis=0)
    circle.plot([0, foot[0]], [0, foot[1]], color=MUTED, lw=1.4, ls=(0, (3, 2)))
    for color, point in zip((PULL, PUSH), points):
        circle.annotate("", point, (0, 0), arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.8", color=color, lw=3, shrinkA=0, shrinkB=0), zorder=3)
    circle.plot(0, 0, "o", color=INK, ms=6, zorder=4)
    circle.annotate(f"$|m_0|$ = {share[0]:.2f}", 0.5 * foot, (0.20, 0.30), arrowprops=dict(arrowstyle="-", color=MUTED), fontsize=11, va="center")
    circle.text(0, 1.06, "every direction that the dipole can have", ha="center", va="bottom", fontsize=10.5)
    circle.text(*(line[1] + [0.0, -0.06]), "on this line the\ntip stays in place", va="top", ha="center", fontsize=10.5)
    circle.text(*(points[0] + [-0.06, 0.13]), "pulls", ha="right", va="center", fontsize=10.5)
    circle.text(*(points[1] + [0.09, 0.11]), "pushes", ha="left", va="center", fontsize=10.5)
    circle.set(aspect="equal", xlim=(-1.9, 1.9), ylim=(-1.2, 1.3), title="b  A line meets a circle in two points at most")
    circle.axis("off")
    print("a, b: closed form and exact directions differ by", [round(float(np.degrees(np.arccos(np.clip(a @ w[2][0], -1, 1)))), 1) for a, w in zip(d[0], ways)], "degrees; ratios",
          [round(float(w[3].ratios[0]), 2) for w in ways], "; within the limits", [within_limits(place, w[2]) for w in ways])

    # c: how many tries until all poses are found
    shares = json.loads((FOLDER / "search" / "guesses.json").read_text())["shares"]
    books = {K: 100 * shares[f"codebook of {K}"][str(K)] for K in (2, 4, 8, 16)}
    curves = (("closed form", INK, "D", {int(m): 100 * v for m, v in shares["closed form"].items()}), ("codebook (vector quantization)", "#00795A", "s", books),
              ("random directions", MUTED, "o", {int(m): 100 * v for m, v in shares["random directions"].items()}))
    for name, color, marker, curve in curves:
        tries.plot(*zip(*curve.items()), color=color, marker=marker, ms=8, lw=2.2, mec="white", mew=1.2, label=name, zorder=3)
    tries.set_xscale("log", base=2)
    tries.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    tries.minorticks_off()
    tries.set(ylim=(0, 104), xlabel="tries at each place of the magnet", ylabel="poses found (%)", title="c  Two tries are enough with the closed form")
    tries.legend(loc="lower right", frameon=False, fontsize=10.5)

    # d: the runs that start in repulsion, seen from the moment when they change from one way to the other
    rows = [r for r in json.loads((FOLDER / "search" / "sheet_changes.json").read_text()) if r["repelled"]]
    changed, before, after = [r for r in rows if r["change"] is not None], 30, 100
    table = np.full((len(changed), before + after + 1), np.nan)
    for row, r in zip(table, changed):
        t = np.arange(len(r["share"])) - r["change"]
        inside = (t >= -before) & (t <= after)
        row[t[inside] + before] = np.array(r["share"])[inside]
    time = 0.1 * np.arange(-before, after + 1)
    for part, color, name in ((time <= 0, PUSH, "magnet pushes the tip"), (time >= 0, PULL, "magnet pulls the tip")):
        change.plot(time[part], table[:, part].T, color=color, lw=1.0, alpha=0.45, zorder=2)
        change.plot([], [], color=color, lw=2.4, label=name)
    change.axhline(1.0, color=INK, lw=1.4, ls=(0, (4, 3)), zorder=5)
    change.text(9.9, 1.03, "the two ways meet here", ha="right", va="bottom", fontsize=10.5)
    change.set(xlim=(-0.1 * before, 0.1 * after), ylim=(0, 1.6), xlabel="time from the change (s)", ylabel="$|m_0|$, the part of the dipole that bends the beam",
               title=f"d  {len(changed)} of {len(rows)} runs change from push to pull")
    change.legend(loc="upper right", frameon=False, fontsize=10.5)
    return save(fig, "two_ways")


def plot_margin():
    """The least error of the magnet that makes the tip snap, against the stiffness ratio that the controller limits."""
    data = {name: np.array(values) for name, values in json.loads((FOLDER / "margins" / "poses.json").read_text()).items()}
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.83, bottom=0.13)
    ratio, shift, pushes = data["ratio"], data["shift"], data["alignment"] < 0
    far = shift > 59.9
    rng = np.random.default_rng(0)
    height = np.where(far, 72 * np.exp(0.10 * rng.uniform(-1, 1, len(shift))), shift)
    for some, color, name in ((~pushes, PULL, "magnet pulls the tip"), (pushes, PUSH, "magnet pushes the tip")):
        ax.scatter(ratio[some], height[some], s=20, color=color, alpha=0.55, lw=0, label=name, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1, 90)
    ax.set_yticks([1, 2, 5, 10, 20, 50, 72], ["1", "2", "5", "10", "20", "50", "none\nwithin 60"])
    ax.minorticks_off()
    ax.set_xlim(0.28, 1.02)
    low = min(1.0, 0.8 * shift.min())
    ax.set_ylim(low, 90)
    for x, text in {0.3: "limit in the first round", paths.MIN_RATIO: "limit in the plans"}.items():
        ax.axvline(x, color=INK, lw=1.3, ls=(0, (4, 3)), zorder=2)
        ax.text(x + 0.006, 1.12 * low, text, fontsize=10.5, color=INK, va="bottom")
    ax.set_xlabel("stiffness ratio (1: as firm as without magnets, 0: snap)")
    ax.set_ylabel("least shift of the magnet that makes the tip snap (mm)")
    above = ratio >= 0.5
    ax.set_title(f"The closest snap is {shift[~above].min():.1f} mm away below a ratio of 0.5, and {shift[above].min():.1f} mm above it", pad=32)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=11, handletextpad=0.2, columnspacing=1.4, borderaxespad=0.3, markerscale=1.5)
    return save(fig, "snap_margin")


def main() -> None:
    figures = dict(ways=plot_two_ways, margin=plot_margin)
    for name in [w for w in sys.argv[1:] if w in figures] or figures:
        print(figures[name]())


if __name__ == "__main__":
    main()
