"""Draws the figures of the two guides, using only the files in this folder.

    COMPILED=1 python3 draw_figures.py                         all of them (about 2 minutes, most of it for the closed loops)
    COMPILED=1 python3 draw_figures.py rod snap                only these
    LIGHT=1 COMPILED=1 python3 draw_figures.py controllers     controllers, round_the_head or landscape for the second scene (step 1),
                                                               and regrasped, for which step 22 has to run first

Run step 18 first, in the same way: the figures of the controllers start from the plan that it stores."""
import os
import pickle
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.patheffects import withStroke

import step20_adapt
from step01_instrument import (AXES, INNER, K_INNER, LIGHT, MU_0, N, N_OVERLAP, OUTER, P0, SOURCE, magnet_moment, to_local, to_world)
from step03_rod import Rod
from step04_dipole import dipole
from step05_loads import CLOSE, CLOSE_CHARGES, FAR_CHARGES, Load, push_between_magnets
from step06_beam import NOMINAL, Beam, Model, example_theta
from step07_solve import solve
from step08_jacobian import add_slopes
from step09_stability import alignment, tip_stiffness
from step10_arm import DIPOLE, arm, theta_of
from step11_limits import HEAD, KEEP_OUT, LEAST_RATIO, TABLE
from step13_hold import hold_tip, ways_to_hold
from step14_state import PATHS, look, trapezoid
from step15_linear import KNEE, LinearController, RealBeam, example, run
from step16_plan import PlanController, local_plan, plan_from, stage_times
from step17_map import KINDS, magnet_places
from step18_multi_solution import FILE, routes_from
from step19_walls import vessel_along

FOLDER = Path(__file__).resolve().parent / "figures"
STORE = Path(tempfile.gettempdir()) / f"from_scratch_runs{'_light' * LIGHT}.pkl"
INK, MUTED, GRID, SKIN = "#1C1C1E", "#6B6B70", "#E4E6EA", "#E3C9B3"
BLUE, ORANGE, YELLOW, SKY, GREEN, PINK = "#0B5FA5", "#D55E00", "#E69F00", "#56B4E9", "#009E73", "#CC79A7"
KIND_COLOR = {"attract": GREEN, "repel": PINK, "torque": YELLOW}
CONTROLLERS = {"inverse Jacobian": INK, "linear MPC": ORANGE, "linear MPC, stability": YELLOW, "one-start MPC": SKY, "multi-solution MPC": BLUE}
plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 9.4, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 8.6,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8.2, "lines.linewidth": 1.7,
                     "font.family": "sans-serif", "font.sans-serif": ["Avenir Next", "Helvetica Neue", "Arial"], "mathtext.fontset": "cm"})


def save(fig, name):
    fig.savefig(FOLDER / f"{name}.svg", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(Path(tempfile.gettempdir()) / f"{name}.png", bbox_inches="tight", pad_inches=0.06, dpi=130)
    plt.close(fig)


def arrow(ax, a, b, color=INK, width=1.3, size=9, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=size, color=color, lw=width, shrinkA=0, shrinkB=0, **kw))


def draw_beam(ax, beam, i, j, alpha=1.0, scale=1.0):
    """The two catheters in the plane of the local axes i and j (mm)."""
    p = 1e3 * to_local(beam.p)
    ax.plot(p[:N_OVERLAP + 1, i], p[:N_OVERLAP + 1, j], color=ORANGE, lw=4.2 * scale, alpha=alpha, solid_capstyle="butt", zorder=4)
    ax.plot(p[N_OVERLAP:, i], p[N_OVERLAP:, j], color=BLUE, lw=2.2 * scale, alpha=alpha, zorder=5)


def draw_magnet(ax, place, dipole, i, j, color=INK, length=50.0, alpha=1.0, label=None):
    """A cylinder of 50 x 50 mm seen from the side, with its dipole as an arrow. `place` in mm."""
    d = np.array([dipole[i], dipole[j]])
    size = np.linalg.norm(d)
    d, across = d / max(size, 1e-9), np.array([-d[1], d[0]]) / max(size, 1e-9)
    c = np.array([place[i], place[j]])
    half = 0.5 * length * (d * max(size, 0.35)), 0.5 * length * across
    corners = [c + half[0] + half[1], c + half[0] - half[1], c - half[0] - half[1], c - half[0] + half[1]]
    ax.add_patch(Polygon(corners, fc="white", ec=color, lw=1.1, alpha=alpha, zorder=6))
    ax.add_patch(Polygon([corners[0], corners[1], c - half[1], c + half[1]], fc=color, ec="none", alpha=0.25 * alpha, zorder=6))
    arrow(ax, c - 0.8 * half[0], c + 0.8 * half[0], color, 1.6, 9, alpha=alpha, zorder=7)


def draw_head(ax, i, j, clearance=True):
    c, a = 1e3 * HEAD.centre, 1e3 * HEAD.axes
    ax.add_patch(Ellipse((c[i], c[j]), 2 * a[i], 2 * a[j], fc=SKIN, ec="#A98467", alpha=0.38, lw=1.0, zorder=1))
    if clearance:
        angle, n = np.linspace(0, 2 * np.pi, 181), np.zeros((181, 3))
        n[:, i], n[:, j] = np.cos(angle), np.sin(angle)
        edge = 1e3 * np.array([HEAD.touching(v) for v in n])
        ax.plot(edge[:, i], edge[:, j], color="#A98467", lw=0.9, ls=(0, (4, 3)), zorder=1)


def frame(ax, i, j, x, y):
    names = "forward (mm)", "sideways (mm)", "up (mm)"
    ax.set(xlim=x, ylim=y, xlabel=names[i], ylabel=names[j], aspect="equal")


# --- the project in one variable ---------------------------------------------------------------------------------------------
def needle():
    import one_variable as one
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": (0.82, 1.1, 1.0)})
    phi, theta = np.radians(32), np.radians(88)
    way = lambda angle, r=1.0: r * np.array([np.cos(angle), np.sin(angle)])
    for x in np.linspace(-0.25, 1.15, 5):          # the field
        for y in np.linspace(-0.25, 1.05, 4):
            arrow(a, np.array([x, y]) - way(theta, 0.1), np.array([x, y]) + way(theta, 0.1), "#C9CCD3", 0.9, 6, zorder=1)
    a.plot([0, 1.18], [0, 0], color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    turn = np.linspace(0, 4 * np.pi + phi, 200)
    a.plot(*(np.linspace(0.02, 0.17, 200) * np.array([np.cos(turn), np.sin(turn)])), color=ORANGE, lw=1.4, zorder=3)
    arrow(a, (0, 0), way(phi, 1.12), BLUE, 3.2, 14, zorder=4)
    arrow(a, (0, 0), way(theta, 0.95), INK, 1.6, 11, zorder=4)
    for low, high, r, text in ((0, phi, 0.62, r"$\varphi$"), (phi, theta, 0.42, r"$\delta$")):
        t = np.linspace(low, high, 40)
        a.plot(r * np.cos(t), r * np.sin(t), color=INK, lw=0.9, zorder=3)
        a.text(*way(0.5 * (low + high), r + 0.1), text, ha="center", va="center", fontsize=10.5, path_effects=[withStroke(linewidth=3, foreground="white")], zorder=5)
    a.text(*(way(phi, 1.12) + [0.03, 0.05]), "needle", color=INK, ha="center", va="bottom", path_effects=[withStroke(linewidth=3, foreground="white")], zorder=5)
    a.text(*(way(theta, 0.95) + [0.0, 0.04]), r"field, direction $\theta$", ha="center", va="bottom", path_effects=[withStroke(linewidth=3, foreground="white")], zorder=5)
    a.text(0.02, -0.21, "spring", ha="center", va="top", path_effects=[withStroke(linewidth=3, foreground="white")], zorder=5)
    a.set(xlim=(-0.4, 1.3), ylim=(-0.42, 1.3), aspect="equal", title="A needle on a spring")
    a.axis("off")
    # the map: angle between needle and field, and strength of the field
    d = np.radians(np.linspace(91, 180, 200))
    b.fill_between(np.degrees(d), np.minimum(-1 / np.cos(d), 9), 9, color=PINK, alpha=0.16, lw=0)
    b.plot(np.degrees(d), -1 / np.cos(d), color=PINK, lw=1.6)
    d = np.radians(np.linspace(2, 178, 400))
    for held in (0.2, 0.5, 0.9, 1.3):
        b.plot(np.degrees(d), held / np.sin(d), color="#B9BCC4", lw=1.0, zorder=1)
    runs = {name: one.run(one.GOALS, stable) for name, stable in (("inverse Jacobian", False), ("with stability", True))}
    colors = {"inverse Jacobian": INK, "with stability": YELLOW}
    for name, log in runs.items():
        jump = np.abs(np.diff(log[:, 0]))
        end = int(np.argmax(jump > 0.5)) + 1 if jump.max() > 0.5 else len(log)  # up to the first snap
        b.plot(np.degrees(log[:end, 1] - log[:end, 0]), log[:end, 2], color=colors[name], lw=2.0, zorder=4)
        c.plot(log[:end, 3], color=colors[name], label=name)
        if end < len(log):
            b.plot(np.degrees(log[end - 1, 1] - log[end - 1, 0]), log[end - 1, 2], "X", color=INK, ms=7, mec="white", mew=0.8, zorder=6)
            c.plot(end - 1, log[end - 1, 3], "X", color=INK, ms=7, mec="white", mew=0.8, zorder=6)
            c.annotate(f"snap: the needle\nflips by {np.degrees(jump[end - 1]):.0f}°", (end - 1, log[end - 1, 3]), (end - 26, 0.55), fontsize=8.2, ha="left",
                       arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=5))
    log = runs["with stability"]
    b.plot(np.degrees(log[0, 1] - log[0, 0]), log[0, 2], "o", color="white", mec=INK, ms=5.5, zorder=6)
    halo = [withStroke(linewidth=3, foreground="white")]
    b.text(np.degrees(log[0, 1] - log[0, 0]) + 2, log[0, 2] + 0.05, "start", fontsize=8.2, path_effects=halo, zorder=7)
    b.plot(90, 1.3, "D", color=ORANGE, ms=4.6, mec="white", mew=0.8, zorder=8)
    b.text(94, 1.4, "gate", fontsize=8.2, color="#A84600", path_effects=halo, zorder=7)
    b.text(150, 1.75, "no rest\nhere", ha="center", va="center", fontsize=8.4)
    b.text(45, 0.92, "attracted", ha="center", fontsize=8.4, color=MUTED)
    b.text(135, 0.92, "repelled", ha="center", fontsize=8.4, color=MUTED)
    for held, level in ((0.2, 1.9), (0.5, 1.72), (0.9, 1.9), (1.3, 1.72)):
        b.text(np.degrees(np.arcsin(held / level)), level, rf"$\varphi$ = {held}" if held == 1.3 else f"{held}", fontsize=7.8, color=INK, ha="center",
               va="center", path_effects=halo, zorder=7)
    b.set(xlim=(0, 180), ylim=(0.88, 2.05), xticks=(0, 45, 90, 135, 180), xlabel=r"angle $\delta$ between needle and field (°)", ylabel="strength $b$ of the field",
          title="All ways to hold it")
    c.axhline(0, color=PINK, lw=1.4)
    c.set(xlim=(0, 160), ylim=(-0.12, 2.95), xlabel="step", ylabel=r"stiffness ratio $\rho$", title="Two controllers")
    c.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02))
    fig.tight_layout(w_pad=1.2)
    save(fig, "needle")


# --- the project as a chain ------------------------------------------------------------------------------------
def chain():
    fig, ax = plt.subplots(figsize=(6.9, 3.2))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 100), ylim=(0, 46))
    ax.axis("off")

    def box(x, y, w, h, title, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=matplotlib.colors.to_rgba(color, 0.10), ec=color, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", weight="bold", fontsize=8.8)
        ax.text(x + w / 2, y + h - 6.0, text, ha="center", va="top", fontsize=7.4, color="#3A3A3C", linespacing=1.25)

    box(0.5, 27, 18, 18, "Robot arm", "where it holds\nthe magnet\nstep 10", MUTED)
    box(27, 27, 23, 18, "Beam model", "energy, forces, balance:\nthe shape\nsteps 1 to 7, and 19", BLUE)
    box(58.5, 27, 19.5, 18, "Slopes", "how the tip and its\nstiffness change\nsteps 8 and 9", BLUE)
    box(83, 27, 16.5, 18, "Limits", "head, table,\nspeeds, snap\nstep 11", MUTED)
    box(58.5, 1, 41, 16.5, "Controller", "QP, linear MPC, plans, map,\nchoice of the best solution\nsteps 12 to 18", GREEN)
    box(27, 1, 23, 16.5, "Real beam", "in the simulation: not\nquite the model's beam\nsteps 15 and 20", ORANGE)
    box(0.5, 1, 18, 16.5, "Estimator", "learns what is wrong\nin the model\nstep 20", PINK)
    arrow(ax, (18.5, 36), (27, 36))
    ax.text(22.7, 37.2, "$r,\\ m$", ha="center", fontsize=9)
    arrow(ax, (50, 36), (58.5, 36))
    ax.text(54.2, 37.2, "$u$, tip", ha="center", fontsize=8.6)
    arrow(ax, (68.2, 27), (68.2, 17.5))
    ax.text(69.2, 22.2, "tip, $k$, $\\rho$ and\ntheir slopes in $z$", fontsize=7.6, va="center", linespacing=1.2)
    arrow(ax, (91.2, 27), (91.2, 17.5))
    arrow(ax, (58.5, 11.5), (50, 11.5))
    ax.text(54.2, 12.6, "change\nof $z$", ha="center", fontsize=7.6, linespacing=1.15)
    arrow(ax, (27, 9), (18.5, 9))
    ax.text(22.7, 10.1, "measured\ntip", ha="center", fontsize=7.6, linespacing=1.15)
    arrow(ax, (9.5, 17.5), (31, 27), connectionstyle="arc3,rad=-0.12")
    ax.text(14.5, 23.6, "parameters", fontsize=7.6, ha="right")
    arrow(ax, (40, 17.5), (40, 27), MUTED, 1.0, 8, "<|-|>", linestyle=(0, (3, 2)))
    ax.text(41, 22.2, "should agree", fontsize=7.6, color=MUTED, va="center")
    save(fig, "chain")


# --- the scene ---------------------------------------------------------------------------------------------------
def scene():
    path, z, u = example()
    beam, (r, R, _) = solve(theta_of(z), u), arm(z[:6])
    place, d = 1e3 * to_local(r), AXES @ R @ DIPOLE
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.5), gridspec_kw={"width_ratios": (1, 1.02)})
    for ax, (i, j) in zip(axes, ((0, 2), (0, 1))):
        draw_head(ax, i, j)
        ax.add_patch(plt.Circle((0, 0), 1e3 * KEEP_OUT, fill=False, ec=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=2))
        goals = 1e3 * path.at(np.linspace(0, path.s[-1], 100))
        ax.plot(goals[:, i], goals[:, j], color=INK, lw=1.2, ls=(0, (2, 1.4)), zorder=9)
        draw_beam(ax, beam, i, j)
        ax.plot(0, 0, "s", color=INK, ms=5, zorder=6)
    side, top = axes
    boxed = dict(fc="white", ec="none", alpha=0.8, pad=0.8)
    side.set_title("From the side")
    side.axhline(1e3 * TABLE, color=MUTED, lw=1.0)
    side.text(-36, 1e3 * TABLE - 5, "lowest height for the magnet", va="top", fontsize=7.8, color=MUTED, bbox=boxed)
    tool = place - 1e3 * 0.16 * R[:, 2] @ AXES.T
    side.plot([place[0], tool[0]], [place[2], tool[2]], color=MUTED, lw=3.0, alpha=0.6, zorder=5, solid_capstyle="round")
    draw_magnet(side, place, d, 0, 2)
    draw_magnet(top, place, d, 0, 1, alpha=0.45)
    side.text(place[0] + 8, 166, "tool of the robot", fontsize=7.8, color=MUTED, va="center", bbox=boxed)
    side.annotate("head", (22, 62), fontsize=8.6, color="#8A6748")
    side.text(3, -17, "insertion point", fontsize=7.8, ha="left", va="center")
    side.text(place[0] + 30, place[2] + 6, "external\nmagnet", fontsize=7.8, va="center", bbox=boxed)
    frame(side, 0, 2, (-40, 245), (-85, 178))
    top.set_title("From above")
    top.annotate("outer catheter", (25, 1), (-18, 26), fontsize=7.8, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7))
    top.annotate("inner catheter", (69, 0), (30, 46), fontsize=7.8, color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    top.annotate("path of the tip", (110, -13), (62, -46), fontsize=7.8, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    top.annotate("magnet, high above", (place[0] + 12, 26), (118, 56), fontsize=7.8, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7), bbox=boxed)
    top.annotate("keep-out circle,\n150 mm", (112, -100), (150, -128), fontsize=7.8, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    top.annotate("nearest place for\nthe magnet's centre", (56, -106), (-34, -138), fontsize=7.8, color="#8A6748",
                 arrowprops=dict(arrowstyle="-", color="#A98467", lw=0.7))
    frame(top, 0, 1, (-40, 255), (-145, 127))
    fig.tight_layout(w_pad=1.5)
    save(fig, "scene")


# --- one tip, two ways ----------------------------------------------------------------------------------------------
def two_ways():
    """The start of the S-bend: the pose that pulls, the pose that pushes, and how they meet when the magnet is lifted off the head."""
    away, target, L_outer = np.array([0.3, 0.0, 1.0]), to_world(np.array([0.078, 0.0, 0.0])), 0.060
    place = HEAD.touching(away)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": (1, 1, 1.12)})
    for ax, name, pose in zip(axes, ("It pulls", "It pushes"), ways_to_hold(to_world(place), target, L_outer)[1]):
        dipole, _, beam = pose
        draw_head(ax, 0, 2)
        draw_beam(ax, beam, 0, 2)
        draw_magnet(ax, 1e3 * place, AXES @ dipole, 0, 2)
        ax.plot(78, 0, "o", mfc="white", mec=INK, ms=5, mew=1.2, zorder=8)
        ax.set_title(name)
        ax.text(100, 38, f"stiffness {1e3 * tip_stiffness(beam)[0]:.0f} mN/m, ratio {beam.ratios[0]:.2f}\nalignment {alignment(beam):+.2f}",
                ha="center", va="center", fontsize=8.0, linespacing=1.3)
        frame(ax, 0, 2, (-20, 222), (-52, 166))
    rows, now = [], ways_to_hold(to_world(place), target, L_outer)[1]
    for lift in np.arange(0.0, 0.03, 0.00025):  # carry both poses on, until they are the same
        there = to_world(place + lift * away / np.linalg.norm(away))
        now = [hold_tip(there, d, L, L_outer, target, beam.u) for d, L, beam in now]
        if None in now or now[0][0] @ now[1][0] > np.cos(np.radians(3)):
            break
        rows.append((ways_to_hold(there, target, L_outer)[0], *(alignment(pose[2]) for pose in now)))
    share, pull, push = np.array(rows).T
    ax = axes[2]
    ax.plot(100 * share, pull, color=GREEN, lw=2.1)
    ax.plot(100 * share, push, color=PINK, lw=2.1)
    end = np.array([100 * share[-1], 0.5 * (pull[-1] + push[-1])])
    ax.plot(*end, "o", color=INK, ms=5, zorder=6)
    ax.annotate("gate: both are\nthe same pose", end, (92, 0.1), fontsize=8.2, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=4))
    ax.text(100 * share[12], pull[12] + 0.03, "pulls", color="#00795A", fontsize=8.6, va="bottom")
    ax.text(100 * share[12], push[12] - 0.04, "pushes", color="#A84C82", fontsize=8.6, va="top")
    ax.set(xlabel="share that holds the beam (%)", ylabel="alignment $a$", title="Magnet lifted off", ylim=(-0.05, 1.05), xlim=(66, 101))
    fig.tight_layout(w_pad=1.2)
    save(fig, "two_ways")


def through_the_gate():
    """The first moments of the S-bend with the linear MPC that knows about stability: both ways to hold the tip from where the magnet is, and the one
    that the robot is in."""
    path, z, u = example()
    path.last = 24
    log = run(LinearController(path, stable=True), path, RealBeam(z, u))
    rows = []
    for t in range(path.last + 1):
        _, poses = ways_to_hold(log["magnet"][t], log["tip"][t], log["z"][t, 7])
        rows.append([value for _, _, beam in poses for value in (alignment(beam), 1e3 * tip_stiffness(beam)[0])])
    rows, time = np.array(rows), 0.1 * np.arange(path.last + 1)
    gate = int(np.argmin(np.abs(rows[:, 0] - rows[:, 2])))
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6))
    for ax, column, name, title in ((axes[0], 0, "alignment", "Alignment"), (axes[1], 1, "k", "Tip stiffness (mN/m)")):
        ax.plot(time, rows[:, column], color=GREEN, lw=1.8, label="the way that pulls")
        ax.plot(time, rows[:, column + 2], color=PINK, lw=1.8, label="the way that pushes")
        ax.plot(time, log[name] * (1e3 if name == "k" else 1), color=INK, lw=3.4, alpha=0.32, label="the robot")
        ax.plot(time[gate], rows[gate, column], "o", color=INK, ms=5, zorder=6)
        ax.set(title=title, xlabel="time (s)", xlim=(0, 2.4))
    axes[0].annotate("gate", (time[gate], rows[gate, 0]), (time[gate] + 0.02, 0.33), fontsize=8.6, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=4))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09), handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(w_pad=1.4)
    save(fig, "through_the_gate")


def the_dip():
    """The tip has to dip by 15 mm: with the magnet above the head, and past the crown."""
    crown = HEAD.touching([1, 0, 0])
    places = {"above the head": HEAD.touching([0, 0, 1]), "past the crown": np.array([*crown[:2], -0.060])}
    way = [np.array([0.105 + 0.003 * f, 0.0, -0.015 * f]) for f in np.linspace(0, 1, 11)]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.95))
    for ax, (name, place) in zip(axes, places.items()):
        d, L, beam = ways_to_hold(to_world(place), to_world(way[0]), 0.040)[1][0]
        for target in way[1:]:
            d, L, beam = hold_tip(to_world(place), d, L, 0.040, to_world(target), beam.u)
        draw_head(ax, 0, 2)
        draw_beam(ax, beam, 0, 2)
        draw_magnet(ax, 1e3 * place, AXES @ d, 0, 2)
        ax.plot(*1e3 * way[-1][[0, 2]], "o", mfc="white", mec=INK, ms=5, mew=1.2, zorder=8)
        ax.axhline(1e3 * TABLE, color=MUTED, lw=1.0)
        ax.set_title(f"Magnet {name}")
        ax.text(0.03, 0.97, f"stiffness {1e3 * tip_stiffness(beam)[0]:.0f} mN/m, ratio {beam.ratios[0]:.2f}", transform=ax.transAxes, va="top", fontsize=8.4)
        frame(ax, 0, 2, (-20, 285), (-100, 205))
    fig.tight_layout(w_pad=1.5)
    save(fig, "the_dip")


# --- what the weight does ---------------------------------------------------------------------------------------------------
def weight():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.5), gridspec_kw={"width_ratios": (1.15, 1)})
    nothing = np.r_[to_world(np.array([0.1, 0.0, 5.0])), np.zeros(3)]
    for loaded, color, name in ((False, MUTED, "without weight"), (True, INK, "with weight")):
        beam = solve(np.r_[nothing, 0.100, 0.060], None, Model(weight=loaded))
        if loaded:
            draw_beam(a, beam, 0, 2)
            tip = 1e3 * to_local(beam.tips[0])
            for m in (INNER, OUTER):
                c = 1e3 * to_local(beam.p[m.node])
                arrow(a, (c[0], c[2] - 1.0), (c[0], c[2] - 1.0 - 26 * 1e3 * m.weight), "#A84600" if m is OUTER else BLUE, 1.6, 9, zorder=8)
                a.text(c[0] - 1.5, c[2] - 1.0 - 17 * 1e3 * m.weight, f"{1e3 * m.weight:.2f} mN", fontsize=8.2, ha="right", va="center")
        else:
            p = 1e3 * to_local(beam.p)
            a.plot(p[:, 0], p[:, 2], color=MUTED, lw=1.2, ls=(0, (4, 2)))
    a.annotate("", (103, 0), (103, tip[2]), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    a.text(105, 0.5 * tip[2], f"{-tip[2]:.0f} mm", va="center", fontsize=8.4)
    a.set(xlim=(-3, 122), ylim=(-33, 5), xlabel="forward (mm)", ylabel="up (mm)", title="No external magnet: the beam sags", aspect="equal")
    distance, M = np.linspace(0.07, 0.17, 80), np.linalg.norm(INNER.moment)
    for side, color, style in ((50, INK, "-"), (30, MUTED, "-")):
        m = magnet_moment(1e-3 * side, 0.0, 1e-3 * side)
        force = np.array([np.linalg.norm(dipole(np.array([d, 0.0, 0.0]), np.array([m, 0.0, 0.0]))[1] @ np.array([M, 0.0, 0.0])) for d in distance])
        b.semilogy(1e3 * distance, 1e3 * force, color=color, ls=style, lw=2.0)
        at = 62 if side == 50 else 40
        b.text(1e3 * distance[at], 1e3 * force[at] * 1.16, f"{side} x {side} mm".replace("x", "\N{MULTIPLICATION SIGN}"), color=INK, fontsize=8.4)
    b.axhline(1e3 * INNER.weight, color=ORANGE, lw=1.4, ls=(0, (4, 2)))
    b.text(71, 1e3 * INNER.weight * 0.87, "weight of the inner ring", fontsize=8.2, color="#A84600", va="top")
    b.set(xlabel="distance from the magnet (mm)", ylabel="most force (mN)", title="What the magnet can carry", xlim=(70, 170), ylim=(0.05, 20))
    b.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    b.minorticks_off()
    fig.tight_layout(w_pad=1.4)
    save(fig, "weight")


# --- the rod ---------------------------------------------------------------------------------------------------------
def rod():
    fig, ax = plt.subplots(figsize=(6.9, 2.55))
    u = np.zeros((N, 3))
    u[:N_OVERLAP, 2], u[N_OVERLAP:, 2] = 3.0, 14.0
    beam = Rod(u, [0.100, 0.070])
    p, t, turns = 1e3 * to_local(beam.p), beam.t @ AXES.T, 1e3 * to_local(beam.pivot)
    x, y = p[:, 0], p[:, 1]
    line = np.empty((2 * N + 1, 3))
    line[::2], line[1::2] = p, turns  # straight from each node to the middle of the segment, and on to the next node
    ax.plot(*line[:2 * N_OVERLAP + 1, :2].T, color=ORANGE, lw=7, alpha=0.55, solid_capstyle="butt", solid_joinstyle="round")
    ax.plot(*line[2 * N_OVERLAP:, :2].T, color=BLUE, lw=3.6, alpha=0.65, solid_joinstyle="round")
    ax.plot(x, y, "o", color=INK, ms=3.2, zorder=5)
    for m, node, color in ((INNER, 24, BLUE), (OUTER, 14, ORANGE)):
        d = t[node, :2] * 1e3 * m.length
        ax.plot([x[node], x[node] + d[0]], [y[node], y[node] + d[1]], color=color, lw=9 if node == 14 else 6, solid_capstyle="butt", zorder=4)
    j, tip = 8, np.array([x[24], y[24]]) + t[24, :2] * 1e3 * INNER.length
    ax.plot(*tip, "o", mfc="white", mec=INK, ms=5, zorder=7)
    c = turns[j, :2]
    ax.plot(*c, "o", mfc="white", mec=GREEN, ms=4.6, mew=1.4, zorder=7)
    arrow(ax, c, tip, GREEN, 1.4, 9)
    ax.text(52, 14.2, r"lever  $x-\bar{p}_j$", color="#00795A", fontsize=8.8, ha="center")
    turn = np.array([-(tip[1] - c[1]), tip[0] - c[0]])
    arrow(ax, tip, tip + 0.22 * turn, PINK, 1.6, 10)
    ax.text(tip[0] - 6, tip[1] + 11, "motion of $x$ when\nsegment $j$ bends more", color=PINK, ha="right", va="center", fontsize=8.6)
    ax.annotate("node $j$", (x[j], y[j]), (x[j] - 14, y[j] + 8), arrowprops=dict(arrowstyle="-", lw=0.7, color=INK), fontsize=8.8)
    ax.annotate(r"$\bar{p}_j$: here segment $j$ turns", c, (c[0] - 4, c[1] - 7.5), arrowprops=dict(arrowstyle="-", lw=0.7, color=GREEN), fontsize=8.8, color="#00795A")
    ax.text(-1, 4.5, "start, node 0", fontsize=8.8)
    ax.annotate("node 14: end of the outer catheter\nand its ring magnet", (x[14], y[14]), (56, -11), fontsize=8.6, color=ORANGE, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.7, color=ORANGE))
    ax.annotate("node 24,\ninner magnet", (x[24] + 0.5, y[24]), (x[24] + 7, y[24] - 5), fontsize=8.6, color=BLUE, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.7, color=BLUE))
    ax.text(12, -13.5, "14 segments of $L_o/14$,\nboth tubes bend together", color=ORANGE, fontsize=8.6, ha="center", va="center")
    ax.text(77, 0.5, "10 segments of $(L_i-L_o)/10$", color=BLUE, fontsize=8.6, ha="left", va="center")
    ax.set(xlim=(-4, 122), ylim=(-17, 36), aspect="equal")
    ax.axis("off")
    save(fig, "rod")


# --- the push between the two tip magnets ------------------------------------------------------------------------------
def tip_magnets():
    gaps = np.r_[np.linspace(0.5, 4, 71), np.linspace(4.05, 12, 60)]
    push, points = [], []
    for gap in gaps:
        beam = Rod(np.zeros((N, 3)), [0.100, 0.100 - 1e-3 * gap])
        push.append(1e3 * push_between_magnets(beam, CLOSE_CHARGES if 1e-3 * gap < CLOSE else FAR_CHARGES).F @ beam.t[-1])
        c = [beam.p[m.node] + 0.5 * m.length * beam.t[m.node] for m in (INNER, OUTER)]
        M = [beam.R[m.node] @ m.moment for m in (INNER, OUTER)]
        points.append(1e3 * (dipole(c[0] - c[1], M[1])[1] @ M[0]) @ beam.t[-1])
    fig, ax = plt.subplots(figsize=(6.9, 2.5))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(gaps, points, color=MUTED, ls=(0, (4, 2)), label="as two point dipoles")
    ax.plot(gaps, push, color=BLUE, lw=2.1, label="charges on the end faces (the model)")
    ax.set(xlim=(0, 12), ylim=(-190, 190), xlabel="distance between the two tips (mm)", ylabel="push on the inner magnet (mN)")
    ax.text(1.35, -125, "pulled into the ring", fontsize=8.4, color=BLUE)
    ax.text(0.12, 88, "pushed away,\nup to 70 mN", fontsize=8.4, color=BLUE)
    ax.legend(loc="lower right")
    save(fig, "tip_magnets")


# --- a snap -------------------------------------------------------------------------------------------------------------
class HeldTip:
    """A spring that holds the inner tip at one place sideways: one more load on the beam, written like a wall (step 19)."""

    def __init__(self, sideways, stiffness=50.0):
        self.goal, self.stiffness, self.radius = sideways, stiffness, 0.0

    def push(self, beam):
        n, tip = AXES[1], beam.tips[0]
        x = (tip - P0) @ n - self.goal
        return [Load("wall", INNER.node, INNER.length, tip, F=-self.stiffness * x * n, T=-self.stiffness * np.outer(n, n),
                     energy=0.5 * self.stiffness * x * x)]


def snap():
    from step06_beam import Beam
    forward, back, u = [], [], solve(example_theta(0)).u
    angles, forward_u = np.arange(0, 91, 1.0), u
    for angle in angles:
        beam = solve(example_theta(angle), u)
        u = beam.u
        forward.append((1e3 * to_local(beam.tips[0])[1], beam.ratios[0]))
    for angle in angles[::-1]:
        beam = solve(example_theta(angle), u)
        u = beam.u
        back.append((1e3 * to_local(beam.tips[0])[1], beam.ratios[0]))
    forward, back = np.array(forward), np.array(back)[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.85), gridspec_kw={"width_ratios": (1, 1.12)})
    jump = int(np.argmax(np.abs(np.diff(forward[:, 0]))))
    u = forward_u
    for angle in np.r_[angles[:jump + 1], np.arange(angles[jump], angles[jump + 1], 0.02)]:  # on in small steps, up to the snap
        beam = solve(example_theta(angle), u)
        sideways = 1e3 * to_local(beam.tips[0])[1]
        if sideways > 10:
            break
        last, tip_there, u = angle, sideways, beam.u
    left.plot(np.r_[angles[:jump + 1], last], np.r_[forward[:jump + 1, 0], tip_there], color=PINK, lw=2.1)
    left.plot(angles, back[:, 0], color=GREEN, lw=2.1)
    arrow(left, (last, tip_there), (last, np.interp(last, angles, back[:, 0]) - 1.5), ORANGE, 1.4, 10, ls=(0, (3, 2)))
    left.plot(last, tip_there, "o", color=ORANGE, ms=5, zorder=6)
    left.text(last + 3, 20, f"snap at {last:.1f}°", color=ORANGE, fontsize=8.6)
    left.text(1, 1, "pushed", color=PINK, fontsize=8.8)
    left.text(52, 45, "pulled", color=GREEN, fontsize=8.8)
    left.set(xlabel="direction of the dipole (degrees)", ylabel="inner tip, sideways (mm)", title="Turning the magnet slowly", xlim=(0, 90))

    def energy(angle, sideways, start):
        beam = solve(example_theta(angle), start, Model(walls=HeldTip(sideways)), tol=1e-6)
        free = Beam(beam.u, example_theta(angle))
        return 1e3 * to_local(beam.tips[0])[1], 1e6 * free.energy(), beam.u

    for angle, shade in ((0, 0.35), (np.round(0.6 * last), 0.6), (last, 1.0), (np.round(last + 8), 1.0)):
        rows, start = [], solve(example_theta(angle), forward_u).u
        for sideways in np.arange(-16, 52.1, 1.0):
            y, e, start = energy(angle, 1e-3 * sideways, start)
            rows.append((y, e))
        rows = np.array(rows)
        color = ORANGE if angle == last else BLUE if angle < last else GREEN
        inside = rows[:, 0] < 47
        right.plot(rows[inside, 0], rows[inside, 1] - rows[0, 1], color=color, alpha=shade, lw=1.9)
        right.text(rows[inside, 0][-1] + 0.8, rows[inside, 1][-1] - rows[0, 1] + (1.2 if angle == last else -1.8 if angle > last else 0),
                   f"{angle:.0f}°", color=color, fontsize=8.4, va="center")
        if angle <= last:
            i = int(np.argmin(np.abs(rows[:, 0] - (tip_there if angle == last else forward[int(angle), 0]))))
            right.plot(rows[i, 0], rows[i, 1] - rows[0, 1], "o", color=color, alpha=shade, ms=5, zorder=6)
    right.set(xlabel="inner tip, held at this place sideways (mm)", ylabel="energy (µJ)", title="Why: the well disappears", xlim=(-17, 53), ylim=(-23, 11.5))
    fig.tight_layout(w_pad=1.6)
    save(fig, "snap")


# --- the check by differences ---------------------------------------------------------------------------------------------
def differences():
    theta = example_theta()
    beam = add_slopes(solve(theta))
    steps = 10.0 ** np.arange(-9.5, -1.9, 0.25)
    central, one_sided = [], []
    for h in steps:
        e = h * np.eye(8)[6]
        plus, minus = (solve(theta + s * e, beam.u, tol=1e-9).tips[0] for s in (1, -1))
        size = np.linalg.norm(beam.J[:3, 6])
        central.append(np.linalg.norm((plus - minus) / (2 * h) - beam.J[:3, 6]) / size)
        one_sided.append(np.linalg.norm((plus - beam.tips[0]) / h - beam.J[:3, 6]) / size)
    fig, ax = plt.subplots(figsize=(6.9, 2.5))
    ax.loglog(1e3 * steps, one_sided, color=MUTED, ls=(0, (4, 2)), label="one-sided,  $(f(x+h)-f(x))/h$")
    ax.loglog(1e3 * steps, central, color=BLUE, label="central,  $(f(x+h)-f(x-h))/2h$")
    ax.set(xlabel="size of the change $h$ of the inner length (mm)", ylabel="difference from the\nanalytic Jacobian (relative)")
    ax.text(4e-7, 3e-6, "rounding", fontsize=8.4, color=MUTED)
    ax.text(0.9, 1e-7, "curvature", fontsize=8.4, color=MUTED)
    ax.legend(loc="upper center")
    save(fig, "differences")


# --- a magnet in the field --------------------------------------------------------------------------------------------------
def field():
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.45))
    x, y = np.meshgrid(np.linspace(-60, 60, 90), np.linspace(-85, 45, 96))
    m = SOURCE * np.array([0.0, -1.0, 0.0])
    B = np.array([[dipole(1e-3 * np.array([a, b - 40.0, 0.0]) + 1e-9, m)[0] for a, b in zip(*row)] for row in zip(x, y)])
    cases = ("Attracted", 0.0, GREEN, "along the field: $a=+1$"), ("Turned", 90.0, YELLOW, "across the field: $a=0$"), ("Repelled", 180.0, PINK, "against the field: $a=-1$")
    for ax, (title, turn, color, text) in zip(axes, cases):
        ax.streamplot(x, y, B[..., 0], B[..., 1], color="#B9BDC6", density=0.75, linewidth=0.7, arrowsize=0.7)
        ax.add_patch(plt.Rectangle((-15, 25), 30, 30, fc="white", ec=INK, lw=1.2, zorder=5))
        ax.add_patch(plt.Rectangle((-15, 25), 30, 15, fc=INK, alpha=0.25, zorder=5))
        arrow(ax, (0, 51), (0, 29), INK, 1.7, 10, zorder=6)
        d = np.array([np.sin(np.radians(turn)), -np.cos(np.radians(turn))])
        c = np.array([0.0, -38.0])
        ax.add_patch(plt.Circle(c, 11, fc="white", ec=color, lw=1.3, zorder=6))
        arrow(ax, c - 9 * d, c + 9 * d, color, 2.2, 11, zorder=7)
        if turn != 90:
            sign = 1 if turn == 0 else -1
            arrow(ax, (22, -38 - 11 * sign), (22, -38 + 11 * sign), color, 1.6, 10, zorder=7)
            ax.text(26, -38, "force", color=color, va="center", fontsize=8.4, zorder=8, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        else:
            ax.add_patch(FancyArrowPatch((15, -29), (15, -47), connectionstyle="arc3,rad=-0.5", arrowstyle="-|>", mutation_scale=10, color=color, lw=1.6, zorder=7))
            ax.text(29, -38, "torque", color=color, va="center", fontsize=8.4, zorder=8, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        ax.set(xlim=(-58, 58), ylim=(-84, 58), aspect="equal")
        ax.set_title(title, color=INK)
        ax.text(0.5, -0.03, text, transform=ax.transAxes, ha="center", va="top", fontsize=8.6)
        ax.axis("off")
    fig.tight_layout(w_pad=0.6)
    save(fig, "field")


# --- small functions of the controllers -----------------------------------------------------------------------------------
def shapes_of_the_cost():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.9, 2.05))
    t = np.linspace(0, 1, 200)
    a.plot(19.2 * t, trapezoid(t), color=INK)
    a.plot(19.2 * t, np.gradient(trapezoid(t), t) / (4 / 3), color=BLUE, ls=(0, (4, 2)))
    a.text(10.6, 0.40, "way", fontsize=8.2)
    a.text(8.2, 0.87, "speed", color=BLUE, fontsize=8.2)
    a.set(xlabel="time (s)", title="Timing of the path", yticks=(0, 0.5, 1))
    e = np.linspace(0, 1.6, 200)
    b.plot(e, 4 * np.minimum(e, 0.5) * (2 * e - np.minimum(e, 0.5)), color=BLUE)
    b.plot(e, 4 * e**2, color=MUTED, ls=(0, (4, 2)), lw=1.2)
    b.axvline(1e3 * KNEE, color=GRID, lw=1.2)
    b.text(0.98, 5.4, "square", color=MUTED, ha="right", fontsize=8.2)
    b.text(1.12, 2.6, "used", color=BLUE, fontsize=8.2)
    b.set(xlabel="tip error (mm)", ylabel="cost per step", title="Price of a tip error", ylim=(0, 7), xlim=(0, 1.6))
    times = stage_times(PATHS["S-bend"], 0)
    c.vlines(times / 10, 0, 1, color=BLUE, lw=1.2)
    c.axvspan(19.2, 24.0, color=GRID, zorder=0)
    c.text(21.6, 1.08, "hold", ha="center", fontsize=8.2, color=MUTED)
    c.set(xlabel="time ahead (s)", title=f"The {len(times)} stages of a plan", yticks=(), ylim=(0, 1.25), xlim=(0, 24.3))
    c.grid(False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "shapes_of_the_cost")


# --- the QP of step 12 -----------------------------------------------------------------------------------------------------
def qp():
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75))
    x, y = np.meshgrid(np.linspace(-1.2, 2.4, 240), np.linspace(-0.4, 3.1, 240))
    for ax, (title, point) in zip(axes, (("The limit must hold", (0.2, 0.9)), ("It may be broken, at a price", (0.5, 1.5)))):
        ax.contour(x, y, (x - 1) ** 2 + (y - 2.5) ** 2, levels=[0.1, 0.4, 1.25, 2.1, 3.2, 4.4, 5.8, 7.4], colors="#C6CAD2", linewidths=0.8)
        line = np.linspace(-1.2, 2.4, 2)
        ax.fill_between(line, -0.4, (2 - line) / 2, color=GREEN, alpha=0.12, lw=0)
        ax.plot(line, (2 - line) / 2, color=GREEN, lw=1.6)
        ax.plot(1, 2.5, "+", color=INK, ms=8, mew=1.6)
        ax.text(1.08, 2.58, "wanted", fontsize=8.4)
        p = np.array(point)
        slope = 2 * (p - [1, 2.5])
        arrow(ax, p, p - 0.28 * slope, BLUE, 1.7, 10, zorder=6)
        arrow(ax, p, p + 0.28 * slope, ORANGE, 1.7, 10, zorder=6)
        ax.plot(*p, "o", color=INK, ms=5.5, zorder=7)
        ax.text(p[0] - 0.36 * slope[0], p[1] - 0.20 * slope[1], "downhill", color=BLUE, fontsize=8.4, va="center")
        ax.text(*(p + 0.14 * slope + [0.20, 0.13 * slope[0] + 0.01]), f"push of the\nlimit, $\\lambda={-slope[0]:.1f}$", color=ORANGE, fontsize=8.4, va="center")
        ax.text(-1.12, -0.27, "allowed:  $x+2y\\leq 2$", color="#00795A", fontsize=8.4)
        ax.set(xlim=(-1.2, 2.4), ylim=(-0.4, 3.1), aspect="equal", title=title)
        ax.grid(False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "qp")


# --- dynamic programming on a small example ----------------------------------------------------------------------------------
def bellman():
    hold, names, links = np.array([4.0, 6.0, 1.0]), ("+ side: soft", "above: softer", "− side: firm"), {0: (0, 1), 1: (0, 1, 2), 2: (1, 2)}
    T = 5
    V, best = np.zeros((T + 1, 3)), np.zeros((T, 3), int)
    V[T] = 2 * hold  # the last one counts twice
    for t in range(T - 1, -1, -1):
        for i in range(3):
            costs = {j: V[t + 1, j] + hold[j] for j in links[i]}
            best[t, i] = min(costs, key=costs.get)
            V[t, i] = costs[best[t, i]]
    fig, ax = plt.subplots(figsize=(6.9, 2.25))
    way = [0]
    for t in range(T):
        way.append(best[t, way[-1]])
    for t in range(T):
        for i in range(3):
            for j in links[i]:
                on = way[t] == i and way[t + 1] == j
                arrow(ax, (t + 0.17, 2 - i + 0.17 * np.sign(i - j) * 0), (t + 1 - 0.17, 2 - j), GREEN if on else "#C9CCD3" if j != best[t, i] else MUTED,
                      2.2 if on else 0.9 if j != best[t, i] else 1.2, 9, zorder=3 if on else 2)
    for t in range(T + 1):
        for i in range(3):
            ax.text(t, 2 - i, f"{V[t, i]:.0f}", ha="center", va="center", fontsize=9, zorder=5,
                    bbox=dict(boxstyle="circle,pad=0.32", fc="white", ec=GREEN if way[t] == i else MUTED, lw=1.8 if way[t] == i else 1.0))
    for i in range(3):
        ax.text(-0.35, 2 - i, f"{names[i]}\ncosts {hold[i]:.0f} per step", ha="right", va="center", fontsize=8.4)
    for t in range(T + 1):
        ax.text(t, -0.55, "now" if t == 0 else f"step {t}", ha="center", va="top", fontsize=8.4, color=MUTED)
    ax.set(xlim=(-1.6, T + 0.4), ylim=(-0.85, 2.4))
    ax.axis("off")
    save(fig, "bellman")
    print("   values now:", V[0], "way:", way)


# --- how a tube resists bending ----------------------------------------------------------------------------------------------
def bending():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.5), gridspec_kw={"width_ratios": (1.35, 1)})
    angle, R = np.radians(np.linspace(62, 118, 80)), 60.0
    arc = lambda r: np.column_stack([r * np.cos(angle), r * np.sin(angle) - R])
    a.add_patch(Polygon(np.vstack([arc(R - 6), arc(R + 6)[::-1]]), fc=BLUE, alpha=0.10, ec="none"))
    for r, color, width, style in ((R + 6, GREEN, 2.0, "-"), (R - 6, PINK, 2.0, "-"), (R, INK, 1.1, (0, (4, 2)))):
        a.plot(*arc(r).T, color=color, lw=width, ls=style)
    for i in (0, -1):
        a.plot(*np.array([arc(R - 6)[i], arc(R + 6)[i]]).T, color=MUTED, lw=1.0)
    a.annotate("", (0, 6), (0, 0), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0, shrinkA=0, shrinkB=0))
    a.text(1.0, 2.8, "$y$", fontsize=10, va="center")
    a.text(0, 8.0, "this fibre is longer by the part $\\kappa\\,y$", ha="center", color="#00795A", fontsize=8.6)
    a.text(0, -8.6, "this one is shorter", ha="center", va="top", color="#A84C82", fontsize=8.6)
    a.text(-30.5, -9.8, "middle line,\nlength unchanged", ha="right", va="center", fontsize=8.2, color=INK)
    a.set(xlim=(-50, 34), ylim=(-16, 12), aspect="equal", title="A bent piece of tube")
    for tube, color in (((3.5, 2.5), ORANGE), ((1.8, 1.2), BLUE)):
        b.add_patch(plt.Circle((0, 0), tube[0] / 2, fc=color, alpha=0.75, ec="none"))
        b.add_patch(plt.Circle((0, 0), tube[1] / 2, fc="white", ec="none"))
    b.text(1.95, 0.75, "outer tube\n3.5 / 2.5 mm\n$EI$ = 13.1 N mm²", color="#A84600", fontsize=8.6, va="center")
    b.text(1.95, -0.85, "inner tube\n1.8 / 1.2 mm\n$EI$ = 0.99 N mm²", color=BLUE, fontsize=8.6, va="center")
    b.plot((0.86, 1.88), (-0.28, -0.75), color=BLUE, lw=0.8)
    b.set(xlim=(-1.9, 4.6), ylim=(-1.9, 1.9), aspect="equal", title="The two tubes, to scale")
    for ax in (a, b):
        ax.axis("off")
    fig.tight_layout(w_pad=0.5)
    save(fig, "bending")


# --- a snap announces itself --------------------------------------------------------------------------------------------------
def fold():
    """Left: the simplest energy with a snap. Right: the beam of step 9 on its way to its snap."""
    def ridge(theta, u):
        """Newton's method without the way downhill: it also ends on ridges."""
        for _ in range(60):
            beam = Beam(u, theta)
            step = np.linalg.solve(beam.hessian(), -beam.gradient())
            u = u + step * min(1.0, 5.0 / np.abs(step).max())
        return Beam(u, theta)

    last, low = solve(example_theta(0)), 0.0
    while True:
        beam = solve(example_theta(low + 0.5), last.u)
        if np.linalg.norm(beam.tips[0] - last.tips[0]) > 0.006:
            break
        last, low = beam, low + 0.5
    high = low + 0.5
    for _ in range(40):  # where the shape ends
        angle = 0.5 * (low + high)
        beam = solve(example_theta(angle), last.u)
        if beam is not None and np.linalg.norm(beam.tips[0] - last.tips[0]) < 0.004:
            low, last = angle, beam
        else:
            high = angle
    print(f"   the snap comes at {low:.3f} degrees")
    before, rows, u = np.array([16, 8, 4, 2, 1, 0.5, 0.25, 0.1]), [], solve(example_theta(0)).u
    for angle in sorted({*np.arange(0.0, low), *(low - before)}):
        theta = example_theta(angle)
        beam = solve(theta, u)
        u = beam.u
        if np.abs(low - before - angle).min() < 1e-9:
            turn = (example_theta(angle + 1e-3) - example_theta(angle - 1e-3)) / 2e-3
            saddle = ridge(theta, (2.0 * last.u - u).reshape(-1))
            rows.append((low - angle, beam.ratios[0], 1e3 * np.linalg.norm(add_slopes(beam).J[:3] @ turn), 1e9 * (saddle.energy() - beam.energy())))
            print("  ", " ".join(f"{v:10.4g}" for v in rows[-1]))
    before, ratio, speed, barrier = np.array(rows).T
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.1))
    x = np.linspace(-2.1, 2.1, 200)
    for mu, color, shade in ((1.2, BLUE, 1.0), (0.4, BLUE, 0.55), (0.0, ORANGE, 1.0)):
        axes[0].plot(x, x**3 / 3 - mu * x, color=color, alpha=shade)
        axes[0].plot(mu**0.5, -2 / 3 * mu**1.5, "o", color=color, alpha=shade, ms=4.5, zorder=5)
        axes[0].text(2.25, 2.1**3 / 3 - mu * 2.1, f"$\\mu={mu:g}$", color=color, alpha=max(shade, 0.7), fontsize=8.2, va="center")
    axes[0].set(title="Simplest snap", xlabel="shape $x$", ylabel="energy", xlim=(-2.2, 4.0), ylim=(-2.2, 3.4), xticks=(), yticks=())
    for ax, y, power, title in ((axes[1], ratio, 0.5, "Stiffness ratio"), (axes[2], speed, -0.5, "Tip speed (mm/°)"), (axes[3], barrier, 1.5, "Barrier (nJ)")):
        ax.loglog(before, y[-1] * (before / before[-1]) ** power, color=MUTED, lw=1.1, ls=(0, (4, 2)))
        ax.loglog(before, y, "o", color=BLUE, ms=4.2)
        ax.set(title=title, xlabel="degrees before the snap", xlim=(25, 0.06), xticks=(10, 1, 0.1))
        ax.set_xticklabels(["10", "1", "0.1"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.text(0.95 if power > 0 else 0.07, 0.93, {0.5: "$\\propto\\sqrt{x}$", -0.5: "$\\propto 1/\\sqrt{x}$", 1.5: "$\\propto x^{3/2}$"}[power],
                transform=ax.transAxes, ha="right" if power > 0 else "left", va="top", fontsize=9.4, color=MUTED)
    axes[1].set(ylim=(0.04, 1), yticks=(0.05, 0.1, 0.2, 0.5, 1))
    axes[1].set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    axes[2].set(ylim=(0.13, 8), yticks=(0.2, 1, 5))
    axes[2].set_yticklabels(["0.2", "1", "5"])
    for ax in axes[1:3]:
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout(w_pad=0.9)
    save(fig, "fold")


# --- a point of the catheter in the wall ----------------------------------------------------------------------------------------
def wall():
    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    angle, bend, R, r = np.radians(np.linspace(40, 122, 200)), 60.0, 19.0, 4.0
    arc = lambda radius: np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    ax.add_patch(Polygon(np.vstack([arc(bend - R), arc(bend + R)[::-1]]), fc=SKIN, alpha=0.25, ec="none"))
    for radius, color, width, style in ((bend + R, "#A98467", 1.8, "-"), (bend - R, "#A98467", 1.8, "-"), (bend, "#A98467", 1.0, (0, (5, 2))),
                                        (bend + R - r, MUTED, 0.9, (0, (1.5, 1.5))), (bend - R + r, MUTED, 0.9, (0, (1.5, 1.5)))):
        ax.plot(*arc(radius).T, color=color, lw=width, ls=style)
    a, plain = np.radians(84), dict(bbox=dict(fc="#F9F4EF", ec="none", pad=0.8), zorder=5)
    n, t = np.array([np.cos(a), np.sin(a)]), np.array([np.sin(a), -np.cos(a)])
    c, x, line = bend * n, (bend + R - r + 3.0) * n, dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=1)
    ax.add_patch(plt.Circle(x, r, fc=BLUE, alpha=0.25, ec=BLUE, lw=1.0, zorder=4))
    ax.plot(*x, "o", color=BLUE, ms=4.5, zorder=7)
    ax.plot(*c, "o", color="#A98467", ms=4.5, zorder=7)
    ax.annotate("", x - 0.6 * t, c - 0.6 * t, arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0, shrinkA=2, shrinkB=2))
    ax.text(*(0.5 * (c + x) - 3.0 * t), "$d$", fontsize=10.5, ha="center", va="center", **plain)
    arrow(ax, c, c + 13 * t, INK, 1.5, 9, zorder=6)
    ax.text(*(c + 14.5 * t - 0.6 * n), "$t$, along the vessel", fontsize=8.8, va="center", **plain)
    arrow(ax, x + 0.7 * t, x + 0.7 * t - 11.0 * n, ORANGE, 2.2, 11, zorder=8)
    ax.text(*(x + 3.0 * t - 8.6 * n), "push $F=-k_w\\varphi\\,n$", color="#A84600", fontsize=8.8, va="center", **plain)
    ax.annotate("$c(s)$: the closest point\nof the centre line", c, (5, 31), fontsize=8.8, va="center", ha="center", linespacing=1.2, arrowprops=line, zorder=6)
    ax.annotate("$\\varphi$: how deep the point $x$\nis in the wall", (bend + R - r + 1.5) * n, (-38, 81), fontsize=8.8, va="center", ha="right", linespacing=1.2, arrowprops=line)
    ax.annotate("$R-r$ from the centre line:\nthe middle of the catheter\nmay come this far", arc(bend + R - r)[44], (64, 72), fontsize=8.8, va="center",
                linespacing=1.2, arrowprops=line)
    ax.annotate("vessel wall", arc(bend + R)[186], (-50, 66), fontsize=8.8, va="center", ha="right", arrowprops=line)
    ax.set(xlim=(-82, 112), ylim=(25, 86), aspect="equal")
    ax.axis("off")
    save(fig, "wall")


# --- the closed loops ---------------------------------------------------------------------------------------------------------
class Recorder(step20_adapt.Estimator):
    """The estimator of step 20, which also writes down what it has learnt at every step."""

    def update(self, *measured):
        if not hasattr(self, "history"):
            self.history = []
        result = super().update(*measured)
        self.history.append((self.x.copy(), np.sqrt(np.diag(self.C))))
        return result


def one_run(name):
    path, z, u = example()
    waited, _, _, plan, _ = pickle.load(open(FILE, "rb"))
    if name in ("nothing", "offset", "parameters and offset"):
        step20_adapt.Estimator = Recorder
        _, log, estimator = step20_adapt.closed_loop(name)
        log["history"] = getattr(estimator, "history", None)
        return name, log
    controller = {"inverse Jacobian": lambda: LinearController(path, 1), "linear MPC": lambda: LinearController(path),
                  "linear MPC, stability": lambda: LinearController(path, stable=True),
                  "one-start MPC": lambda: PlanController(path, local_plan(path, z, u)),
                  "multi-solution MPC": lambda: PlanController(waited, plan)}[name]()
    return name, run(controller, waited if name == "multi-solution MPC" else path, RealBeam(z, u))


def runs():
    """All closed loops of steps 15 to 20, side by side; kept for the next time as long as the steps stay the same."""
    version = [(p.name, p.stat().st_mtime) for p in [*sorted(Path(__file__).resolve().parent.glob("step*.py")), FILE]]
    if STORE.exists():
        stored = pickle.load(open(STORE, "rb"))
        if stored["version"] == version:
            return stored["runs"]
    names = [*CONTROLLERS] if LIGHT else [*CONTROLLERS, "nothing", "offset", "parameters and offset"]
    with Pool(8) as pool:
        logs = dict(pool.imap_unordered(one_run, names))
    pickle.dump({"version": version, "runs": logs}, open(STORE, "wb"))
    return logs


def longest_wait():
    return pickle.load(open(FILE, "rb"))[0].wait


def since_start(name, log):
    """Time in seconds since the tip set off."""
    return 0.1 * (np.arange(len(log["k"])) - (longest_wait() if name == "multi-solution MPC" else 0))


def controllers():
    logs = runs()
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6))
    for name, color in CONTROLLERS.items():
        log, t = logs[name], since_start(name, logs[name])
        width = 2.4 if name.startswith("multi") else 1.3 if name in ("inverse Jacobian", "linear MPC") else 1.7
        axes[0].plot(t, np.maximum(1e3 * log["error"], 1e-3), color=color, lw=width, label=name)
        axes[1].plot(t, 1e3 * log["k"], color=color, lw=width)
        axes[2].plot(t, log["ratio"], color=color, lw=width)
    axes[0].set(yscale="log", title="Tip error (mm)", ylim=(8e-4, 90), xlabel="time (s)")
    axes[1].set(yscale="log", title="Tip stiffness (mN/m)", xlabel="time (s)", ylim=(0.5, 200))
    axes[1].set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    axes[1].minorticks_off()
    axes[2].axhline(LEAST_RATIO, color=MUTED, lw=1.0, ls=(0, (3, 2)))
    axes[2].set(title=f"Stiffness ratio (limit: {LEAST_RATIO})", xlabel="time (s)", ylim=(0, 1))
    for ax in axes:
        ax.axvspan(19.2, 24, color=GRID, zorder=0, alpha=0.7)
        ax.set_xlim(-0.1 * longest_wait(), 24)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.15), handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(w_pad=1.0)
    save(fig, "controllers" + "_light" * LIGHT)


def round_the_head():
    logs = runs()
    path, *_ = example()
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.45))
    for ax, (i, j), title in zip(axes, ((0, 1), (1, 2)), ("From above", "From the crown, along the catheter")):
        draw_head(ax, i, j)
        for name in ("linear MPC", "inverse Jacobian", "linear MPC, stability", "one-start MPC", "multi-solution MPC"):
            log, color = logs[name], CONTROLLERS[name]
            places = 1e3 * to_local(log["magnet"])
            ax.plot(places[:, i], places[:, j], color=color, lw=2.6 if name.startswith("multi") else 1.4, label=name, zorder=4)
            ax.plot(places[-1, i], places[-1, j], "o", color=color, ms=6 if name.startswith("multi") else 4.5, zorder=6)
        start = 1e3 * to_local(logs["linear MPC"]["magnet"][0])
        ax.plot(start[i], start[j], "o", mfc="white", mec=INK, ms=6.5, mew=1.4, zorder=7)
        goals = 1e3 * path.at(np.linspace(0, path.s[-1], 100))
        ax.plot(goals[:, i], goals[:, j], color=INK, lw=1.1, ls=(0, (2, 1.4)), zorder=6)
        end = logs["multi-solution MPC"]["beam"][-1]
        draw_beam(ax, type("Beam", (), {"p": end}), i, j)
        ax.set_title(title)
    axes[0].text(start_x(logs) + (8 if LIGHT else -3), -15, "start", fontsize=8.4, ha="left" if LIGHT else "right")
    frame(axes[0], 0, 1, (-15, 262), (-138, 138))
    frame(axes[1], 1, 2, (138, -138), (-105, 171))
    handles = dict(zip(*axes[0].get_legend_handles_labels()[::-1]))
    fig.legend([handles[n] for n in CONTROLLERS], list(CONTROLLERS), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(w_pad=1.2)
    save(fig, "round_the_head" + "_light" * LIGHT)


def start_x(logs):
    return 1e3 * to_local(logs["linear MPC"]["magnet"][0])[0]


def both_ways_at(job):
    """For one place of the magnet: (alignment, k, ratio) of the poses that pull and push, or None."""
    place, target, L_outer = job
    share, poses = ways_to_hold(to_world(place), to_world(target), L_outer)
    if share >= 1.0:
        return share, None, None
    return share, *(None if q is None else (alignment(q[2]), 1e3 * tip_stiffness(q[2])[0], q[2].ratios[0]) for q in poses)


def the_map():
    """At the start of the path: from which places the magnet can hold the tip by pulling, and from which by pushing."""
    from matplotlib.colors import LinearSegmentedColormap
    path, z, u, plan, m = pickle.load(open(FILE, "rb"))
    shades = LinearSegmentedColormap.from_list("shades", ["#E3ECF6", "#8FB6DB", "#2F6CA8", "#0A2C50"])
    unrolled = lambda place: (np.degrees(np.arctan2(place[..., 1], place[..., 2])), 1e3 * place[..., 0])
    places = magnet_places()
    with Pool() as pool:
        found = pool.map(both_ways_at, [(place, path.at([0.0])[0], z[7]) for place in places])
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), sharey=True)
    for ax, way, title in zip(axes, (1, 2), ("Pulling the tip", "Pushing it")):
        weak = np.array([f[0] >= 1.0 for f in found])
        gone = np.array([f[0] < 1.0 and (f[way] is None or f[way][2] < LEAST_RATIO) for f in found])
        good = ~weak & ~gone
        ax.plot(*unrolled(places[weak]), "o", color="#D5D8DE", ms=3.4, zorder=2)
        ax.plot(*unrolled(places[gone]), "x", color=PINK, ms=4.6, mew=1.2, zorder=2)
        dots = ax.scatter(*unrolled(places[good]), c=[found[i][way][1] for i in np.flatnonzero(good)], cmap=shades, vmin=0, vmax=90, s=62, ec="white", lw=0.8, zorder=3)
        ax.set(title=title, xlabel="round the head (degrees; 0 is above)", xlim=(-145, 145), xticks=(-120, -60, 0, 60, 120))
        ax.text(0.98, 0.03, "+ side", transform=ax.transAxes, ha="right", fontsize=8.2, color=MUTED)
        ax.text(0.02, 0.03, "\N{MINUS SIGN} side", transform=ax.transAxes, fontsize=8.2, color=MUTED)
        print(f"   {title}: {good.sum()} of {len(places)} places, {weak.sum()} too weak, {gone.sum()} not stable enough")
    axes[0].set(ylabel="along the head (mm)", ylim=(55, 262))
    at = unrolled(to_local(plan_start(z)))
    axes[1].plot(*at, "o", mfc="none", mec=ORANGE, ms=11, mew=1.6, zorder=5)
    axes[1].annotate("start of\nthe example", at, (52, 106), fontsize=8.2, color="#A84600", ha="center", arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, shrinkB=7))
    bar = fig.colorbar(dots, ax=axes, pad=0.02, aspect=24, ticks=[0, 30, 60, 90])
    bar.outline.set_visible(False)
    bar.set_label("tip stiffness (mN/m)")
    marks = [plt.Line2D([], [], marker="o", color="#D5D8DE", ls="", ms=4), plt.Line2D([], [], marker="x", color=PINK, ls="", ms=5, mew=1.2)]
    fig.legend(marks, ["magnet too weak from here", f"not stable, or ratio below {LEAST_RATIO}"], loc="lower center", ncol=2, bbox_to_anchor=(0.45, -0.17))
    save(fig, "the_map")


def plan_start(z):
    return arm(z[:6])[0]


def sqp():
    """The cost of one plan, iteration by iteration, with and without two of the tricks of step 16."""
    import step16_plan as plans
    _, z, u, _, m = pickle.load(open(FILE, "rb"))
    m, learn, solve_one, solved = m.waiting(16), plans.learn_bend, plans.best_change, [0]
    path = m.path

    def counted(*problem):
        solved[0] += 1
        return solve_one(*problem)

    plans.best_change = counted
    kind = 2
    first = plan_from(path, *m.motion(m.route(m.value(kind), z, look(z, u).alignment)[1], z, u), KINDS[kind])
    lines = {}
    for name, loose, bend in (("as in step 16", True, True), ("full weight on the tip error from the start", False, True), ("without the learnt curvature", True, False)):
        plans.learn_bend = learn if bend else lambda *_: None
        plan, costs, solved[0] = plans.replace(first), [], 0
        for tight, count in ((plans.LOOSE, 40), (1.0, 100)) if loose else ((1.0, 140),):
            plan.tight, plan.bends, plan.trust = tight, [None] * len(plan.states), 1.0
            for _ in range(count):
                before = plan.cost
                plan = plans.improve(plan, 0, z, np.zeros(8), 1, 6)
                full = plans.replace(plan, tight=1.0)
                costs.append((solved[0], plans.cost_of(full, plan.states, 0, z, np.zeros(8))[0]))
                if tight < 1.0 and len(costs) > 8 and plan.cost > 0.99 * before:
                    break
        lines[name] = np.array(costs)
        plans.learn_bend = learn
    plans.best_change = solve_one
    fig, ax = plt.subplots(figsize=(6.9, 2.6))
    for (name, costs), color, style in zip(lines.items(), (BLUE, ORANGE, MUTED), ("-", "-", (0, (4, 2)))):
        ax.plot(*costs.T, color=color, ls=style, label=name)
        print("  ", name, "- cost after 20, 50, 100, 200 QPs and at the end:", [round(float(costs[costs[:, 0] <= n][-1, 1]), 2) for n in (20, 50, 100, 200, 9999)])
    ax.set(xlabel="QPs solved", ylabel="cost of the plan", xlim=(0, 150), ylim=(3.6, 8))
    ax.legend(loc="upper right")
    save(fig, "sqp")


def regrasped():
    """The switched-off catheter, and what the regrasp of step 22 does with it. Needs LIGHT=1, and step 22 run before."""
    import step22_regrasp as s22
    logs = pickle.load(open(s22.LOGS, "rb"))
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.1))
    gaps = np.r_[np.arange(2.5, 10, 0.25), np.arange(10, 21, 1.0)]
    axes[0, 0].plot(gaps, [1e3 * s22.moved_by_turning(1e-3 * gap) for gap in gaps], color=INK)
    axes[0, 0].set(yscale="log", xlim=(0, 20), ylim=(0.4, 9), xlabel="distance of the tip magnets (mm)", ylabel="mm", title="A turn of the magnet moves the tip by")
    axes[0, 0].set_yticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"])
    axes[0, 0].minorticks_off()
    wait = 0.1 * logs["regrasp"][0]
    for ax, title, unit, of in ((axes[0, 1], "Distance of the tip magnets", "mm", lambda log: 1e3 * (log["z"][:, 6] - log["z"][:, 7])),
                                (axes[1, 0], "Alignment $a$", "", lambda log: log["alignment"]), (axes[1, 1], "Tip stiffness $k$", "mN/m", lambda log: 1e3 * log["k"])):
        ax.axvspan(0, wait, color="#EEF0F3", lw=0, zorder=0)
        for name, color, width in (("local plan", SKY, 1.7), ("regrasp", BLUE, 2.4)):
            y = of(logs[name][1])
            ax.plot(0.1 * np.arange(len(y)), y, color=color, lw=width, label=name)
        ax.set(title=title, xlabel="time (s)", ylabel=unit, xlim=(0, 0.1 * (len(y) - 1)))
    axes[0, 1].axhline(1e3 * s22.OFF, color=MUTED, lw=1, ls=(0, (4, 3)))
    axes[0, 1].text(0.1 * len(y) - 0.3, 1e3 * s22.OFF + 0.5, "switched off", fontsize=8.2, color=MUTED, ha="right", va="bottom")
    axes[1, 0].set(ylim=(-1.05, 1.05), yticks=[-1, 0, 1])
    axes[1, 0].text(wait + 0.3, 0.42, "grey: the tip waits", fontsize=8.2, color=MUTED, va="center")
    axes[1, 0].legend(loc="center right", bbox_to_anchor=(1.0, 0.70), handlelength=1.8)
    axes[1, 1].set(ylim=(0, None))
    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    save(fig, "regrasped")


def vessel():
    path, z, u = example()
    walls = vessel_along(path, 3.5e-3)
    model, free, held = Model(walls=walls), None, None
    for fed in np.arange(0.0, 0.021, 0.002):
        theta = theta_of(z) + np.r_[np.zeros(6), fed, 0.0]
        free, held = solve(theta, free.u if free else u), solve(theta, held.u if held else u, model)
    free, held = add_slopes(free), add_slopes(held)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75))
    centre = 1e3 * to_local(walls.points)
    for ax, j, title in zip(axes, (1, 2), ("From above", "From the side")):
        flat = centre[:, [0, j]]
        t = np.gradient(flat, axis=0)
        n = np.column_stack([-t[:, 1], t[:, 0]]) / np.linalg.norm(t, axis=1)[:, None]
        for side in (1, -1):
            ax.plot(*(flat + side * 3.5 * n).T, color="#A98467", lw=1.4)
        ax.plot(*flat.T, color="#A98467", lw=0.8, ls=(0, (2, 2)))
        draw_beam(ax, free, 0, j, 0.35)
        draw_beam(ax, held, 0, j)
        for beam, color in ((held, GREEN), (free, MUTED)):
            at, d = 1e3 * to_local(beam.tips[0])[[0, j]], (AXES @ beam.J[:3, 6])[[0, j]]
            arrow(ax, at, at + 8.0 * d, color, 1.9, 11, zorder=8)
        ax.set_title(title)
        frame(ax, 0, j, (48, 122), (-24, 20) if j == 1 else (-8, 42))
    axes[1].text(89.5, 34.5, "without the vessel", color=INK, fontsize=8.2, ha="left", va="center")
    axes[1].text(97, -2, "in the vessel", color=BLUE, fontsize=8.2, ha="left", va="center")
    fig.tight_layout(w_pad=1.2)
    save(fig, "vessel")
    for name, beam in (("in the vessel", held), ("without it", free)):
        print(f"   {name}: when fed by 1 mm, the tip moves by {AXES @ beam.J[:3, 6]} mm")


def learning():
    logs = runs()
    colors = {"nothing": INK, "offset": ORANGE, "parameters and offset": BLUE}
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.45), gridspec_kw={"width_ratios": (1.25, 1, 1)})
    for name, color in colors.items():
        log = logs[name]
        axes[0].plot(0.1 * np.arange(len(log["error"])), 1e3 * log["error"], color=color, label=f"learns {name}", lw=1.6)
    axes[0].set(yscale="log", ylim=(0.02, 60), xlim=(0, 24), xlabel="time (s)", title="Tip error (mm)")
    x, sigma = (np.array(c) for c in zip(*logs["parameters and offset"]["history"]))
    t = 0.1 * np.arange(len(x))
    percent = lambda v: 100 * np.expm1(v)
    for ax, column, shown, title in ((axes[1], 0, percent, "Inner tube, stiffness (%)"), (axes[2], 2, np.degrees, "Start turned sideways (°)")):
        ax.fill_between(t, shown((x - sigma)[:, column]), shown((x + sigma)[:, column]), color=SKY, alpha=0.3, lw=0)
        ax.plot(t, shown(x[:, column]), color=BLUE)
        ax.axhline(shown(step20_adapt.REAL[column]), color=GREEN, ls=(0, (4, 2)), lw=1.4)
        ax.set(xlabel="time (s)", title=title, xlim=(0, 24))
    axes[1].text(23.6, -23.5, "real beam", color="#00795A", va="top", ha="right", fontsize=8.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), handlelength=1.8)
    fig.tight_layout(w_pad=1.0)
    save(fig, "learning")


def landscape():
    """The firmest hold that the map has for every moment and every place round the head, and where the controllers take the magnet."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    path, z, u, plan, m = pickle.load(open(FILE, "rb"))
    logs = runs()
    round_head = lambda place: np.degrees(np.arctan2(place[..., 1], place[..., 2]))
    where, k = round_head(m.place), 1e3 * np.exp(m.log_k)
    edges = np.arange(-155.0, 156.0, 10.0)
    best = np.full((len(edges) - 1, len(m.points)), np.nan)
    for row, angle in enumerate(edges[:-1] + 5.0):
        for point in range(len(m.points)):
            near = (m.point == point) & (np.abs(where - angle) < 11.0)  # the places of the map are up to 15 degrees apart
            if near.any():
                best[row, point] = k[near].max()
    way = m.path.travelled[:m.path.steps + 1]
    time = np.interp(m.points, way, 0.1 * np.arange(len(way)))
    sides = np.r_[-0.1 * path.wait, 0.5 * (time[1:] + time[:-1]), 24.0]
    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    greys = LinearSegmentedColormap.from_list("greys", ["#F1F2F4", "#BFC3CB", "#7C828E", "#3A3E48"])
    mesh = ax.pcolormesh(sides, edges, np.ma.masked_invalid(best), cmap=greys, norm=LogNorm(5, 110), ec="white", lw=0.6)
    for name, color in CONTROLLERS.items():
        where = round_head(to_local(logs[name]["magnet"]))
        width = 2.8 if name.startswith("multi") else 1.6
        ax.plot(since_start(name, logs[name]), where, color=color, lw=width, label=name, zorder=5, path_effects=[withStroke(linewidth=width + 1.8, foreground="white")])
    ax.set(xlabel="time (s)", ylabel="magnet, round the head\n(degrees; 0 is above)", xlim=(-0.1 * path.wait, 24), ylim=(edges[0], edges[-1]), yticks=(-120, -60, 0, 60, 120))
    ax.grid(False)
    for at, text in ((0.0, "the tip sets off"), (19.2, "the tip arrives")):
        ax.axvline(at, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.text(at, edges[-1] + 3, text, ha="left" if at <= 0.1 * path.wait and not path.wait else "center", fontsize=8.2)
    bar = fig.colorbar(mesh, ax=ax, pad=0.02, aspect=24, ticks=[5, 10, 20, 40, 80])
    bar.ax.set_yticklabels(["5", "10", "20", "40", "80"])
    bar.ax.minorticks_off()
    bar.outline.set_visible(False)
    bar.set_label("firmest hold there (mN/m)")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.45, -0.24), handlelength=1.8, columnspacing=1.6)
    save(fig, "landscape" + "_light" * LIGHT)


def fit():
    """What a few measured tips say about two of the eight parameters."""
    log = runs()["parameters and offset"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.55))
    circle = np.array([np.cos(np.linspace(0, 2 * np.pi, 181)), np.sin(np.linspace(0, 2 * np.pi, 181))])
    truth, H = step20_adapt.belief_for(step20_adapt.REAL), {}
    for step in range(0, 200, 8):
        beam = solve(theta_of(log["z"][step]) + np.r_[np.zeros(6), truth.feed], log["u"][step], truth.model)
        H[step] = step20_adapt.slopes_in_x(add_slopes(beam), step20_adapt.REAL)
    unit = np.array([100, 100, np.degrees(1), np.degrees(1), 1e3, 1e3, 1e3, 1e3])
    for ax, pair, names in ((axes[0], (2, 4), ("start turned sideways (°)", "start shifted\nsideways (mm)")),
                            (axes[1], (1, 0), ("outer tube, stiffness (%)", "inner tube,\nstiffness (%)"))):
        for steps, color, label in (((), "#B9BDC6", "before the first sample"), ((8,), SKY, "1 sample"), (range(8, 40, 8), BLUE, "4 samples, 3 s"),
                                    (range(96, 200, 8), INK, "13 samples, 10 s")):
            C = np.linalg.inv(np.diag(step20_adapt.PRIOR**-2.0) + sum((H[s].T @ H[s] for s in steps), np.zeros((8, 8))) / step20_adapt.LEAST_NOISE**2)
            two = C[np.ix_(pair, pair)]
            ax.plot(*((np.linalg.cholesky(two) @ circle).T * unit[list(pair)]).T, color=color, lw=1.8, label=label)
            print(f"   {names[0]}, {label}: 1 sigma {np.sqrt(np.diag(two)) * unit[list(pair)]}, correlation {two[0, 1] / np.sqrt(two[0, 0] * two[1, 1]):.2f}")
        ax.set(xlabel=f"error, {names[0]}", ylabel=f"error, {names[1]}")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fit")


MODEL_FIGURES = needle, chain, scene, two_ways, through_the_gate, the_dip, weight, rod, tip_magnets, snap, differences, field, shapes_of_the_cost, qp, bellman, bending, fold, wall
RUN_FIGURES = controllers, round_the_head, the_map, sqp, vessel, learning, landscape, fit
LIGHT_FIGURES = regrasped,


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    wanted = sys.argv[1:]
    for figure in MODEL_FIGURES + RUN_FIGURES + LIGHT_FIGURES * LIGHT:
        if wanted and figure.__name__ not in wanted:
            continue
        if figure in (snap, fold) and os.environ.get("COMPILED"):  # they need more of a beam than the C code offers
            subprocess.run([sys.executable, __file__, figure.__name__], env={k: v for k, v in os.environ.items() if k != "COMPILED"}, check=True)
        else:
            figure()
            print(figure.__name__, flush=True)
