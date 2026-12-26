"""Draws the figures of the paper from the stored results, in the size in which they are printed.

    python3 make_figures.py               all of them, into figures/ (two minutes)
    python3 make_figures.py teaser runs   only these

The results come from scripts/dual_catheter_multisolution_study.py, dual_catheter_equilibria.py, dual_catheter_two_sheets.py and
dual_catheter_lumen_contact.py, in the four settings of SETTINGS. Each figure that needs the model runs in the setting that MODEL_OF gives.
`teaser`, `model` and `plans` also read the pose maps, which the study keeps with the temporary files (it makes them again if they are gone).

Places are in mm from the insertion point: x forward, y to the right, z up.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.patheffects import withStroke
from scipy.spatial import ConvexHull, cKDTree

import plot_dual_catheter_multisolution as old
import dual_catheter_paths as paths_module               # after the line above, which adds the project to the path
import instrument_spec_dual as spec

SETTINGS = {"50mm": "Strong magnet, with weight", "50mm_weightless": "Strong magnet, balanced", "30mm": "Small magnet, with weight", "30mm_weightless": "Small magnet, balanced"}
SETUP, MODEL_OF = os.environ.get("DUAL_CATHETER_SETUP", "50mm"), {"plans": "30mm_weightless", "learning": "30mm", "contact": "30mm"}    # others: 50mm
MAGNET_MM = 1e3 * spec.EPM.length_m
COLUMN, PAGE = 3.5, 7.16                                 # widths of a column and of a page, inches
INK, MUTED, GRID, SKIN = "#1C1C1E", "#66666B", "#E4E6EA", "#E3C9B3"
INNER, OUTER, BAND = "#0072B2", "#D55E00", "#CFCFCF"
ATTRACT, TURN, REPEL = "#009E73", "#E69F00", "#B8548F"
CONTROLLERS, LEVELS = old.CONTROLLERS, old.LEVELS
SHORT = {"inverse Jacobian": "Inverse Jacobian", "linear MPC": "Linear MPC", "stable linear MPC": "Linear MPC, stability", "one-start MPC": "NMPC, one solution",
         "multi-solution MPC": "Multi-solution MPC"}
N_OVERLAP = old.N_OVERLAP
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.8, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 4, "axes.labelsize": 7.5, "axes.labelpad": 2.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "legend.handlelength": 1.6, "lines.linewidth": 1.3, "pdf.fonttype": 42, "figure.facecolor": "white"})


def save(fig, name) -> None:
    fig.savefig(HERE / "figures" / f"{name}.pdf", dpi=400)
    fig.savefig(Path(tempfile.gettempdir()) / f"paper_{name}.png", dpi=200)          # to look at
    plt.close(fig)


def label(ax, letter, title="", x=0.0, y=1.0, **kw) -> None:
    ax.set_title(f"({letter}) {title}", **kw) if not kw.pop("free", False) else ax.text(x, y, f"({letter}) {title}", transform=ax.transAxes, fontsize=7.8, fontweight="bold", va="top")


def arrow(ax, a, b, color=INK, width=1.0, size=7, style="-|>", **kw) -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=size, color=color, lw=width, shrinkA=0, shrinkB=0, **kw))


# ---------------------------------------------------------------------------
# The scene, seen from any side: everything stays a line drawing
# ---------------------------------------------------------------------------
class View:
    """Draws places in mm on flat axes, seen from far away. The eye is `up` degrees above the catheter and `right` degrees round to its right,
    starting from in front of the crown."""

    def __init__(self, ax, up, right):
        self.ax, (e, a) = ax, np.radians([up, -right])                     # y points to the right, so the angle turns the other way
        self.toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        across = np.array([-np.sin(a), np.cos(a), 0.0])
        flip = np.array([1.0, -1.0, 1.0])                                  # (x forward, y left, z up) is right-handed
        self.axes, self.toward = np.array([across, np.cross(self.toward, across)]) * flip, self.toward * flip
        ax.set_aspect("equal")
        ax.axis("off")

    def __call__(self, points) -> np.ndarray:
        return np.asarray(points, float) @ self.axes.T

    def line(self, points, **kw) -> None:
        self.ax.plot(*self(points).T, **kw)

    def head(self, alpha=0.38) -> None:
        c, a = old.HEAD["centre"], old.HEAD["semi_axes"]
        size, turn = np.linalg.eigh(self.axes * a**2 @ self.axes.T)
        place, angle = self(c), np.degrees(np.arctan2(turn[1, 1], turn[0, 1]))
        self.ax.add_patch(Ellipse(place, 2 * np.sqrt(size[1]), 2 * np.sqrt(size[0]), angle=angle, fc=SKIN, ec="#A98467", lw=0.8, alpha=alpha, zorder=1))
        self.ax.add_patch(Ellipse(place, 2 * np.sqrt(size[1]), 2 * np.sqrt(size[0]), angle=angle, fc="none", ec="#A98467", lw=0.8, zorder=2))
        t = np.linspace(0, 2 * np.pi, 181)
        for i, j in ((0, 1), (0, 2), (1, 2)):                              # three great curves; the side that the eye sees is stronger
            normal = np.zeros((len(t), 3))
            normal[:, i], normal[:, j] = np.cos(t), np.sin(t)
            front = (normal / a) @ self.toward > 0
            curve = self(c + a * normal)
            for part, strength in ((front, 0.55), (~front, 0.18)):
                self.ax.plot(*np.where(part[:, None], curve, np.nan).T, color="#A98467", lw=0.6, alpha=strength, zorder=2)

    def beam(self, nodes, alpha=1.0, scale=1.0, zorder=5, plain=False) -> None:
        """`plain`: in grey, where colours stand for controllers or plans."""
        nodes = np.asarray(nodes)
        self.line(nodes[:N_OVERLAP + 1], color="#8A8F96" if plain else OUTER, lw=3.0 * scale, alpha=alpha, solid_capstyle="butt", zorder=zorder)
        self.line(nodes[N_OVERLAP:], color="#8A8F96" if plain else INNER, lw=1.7 * scale, alpha=alpha, zorder=zorder)

    def insertion(self) -> None:
        self.ax.plot(*self([0, 0, 0]), "s", color=INK, ms=4, zorder=6)

    def magnet(self, place, dipole, color, zorder=6, alpha=0.45, size=MAGNET_MM) -> None:
        """The external cylinder, as long as wide, with its dipole."""
        d, half = np.asarray(dipole) / np.linalg.norm(dipole), 0.5 * size
        across, t = np.linalg.svd(d[None])[2][1:], np.linspace(0, 2 * np.pi, 49)
        ring = half * (np.cos(t)[:, None] * across[0] + np.sin(t)[:, None] * across[1])
        ends = [self(place + s * half * d + ring) for s in (-1, 1)]
        every = np.vstack(ends)
        self.ax.add_patch(Polygon(every[ConvexHull(every).vertices], fc="white", ec="none", zorder=zorder))
        self.ax.add_patch(Polygon(every[ConvexHull(every).vertices], fc=color, ec=color, lw=0.8, alpha=alpha, zorder=zorder))
        near = ends[int(d @ self.toward > 0)]
        self.ax.add_patch(Polygon(near, fc="white", ec=color, lw=0.7, alpha=0.55, zorder=zorder))
        arrow(self.ax, self(place - 0.8 * half * d), self(place + 1.0 * half * d), INK, 1.1, 7, zorder=zorder + 1)

    def scale(self, corner, length=50) -> None:
        x, y = corner
        self.ax.plot([x, x + length], [y, y], color=INK, lw=1.4, solid_capstyle="butt")
        self.ax.annotate(f"{length} mm", (x + length / 2, y), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.5)


def results(setup=SETUP) -> Path:
    """The folder with the results in one of the settings."""
    return old.FOLDER.parent.with_name(spec.RESULTS.removesuffix(spec.SETUP.folder) + spec.SETUPS[setup].folder) / "multisolution"


def load(name, setup=SETUP):
    return json.loads((results(setup) / name).read_text())


def poses_of(path_name, chosen) -> list[dict]:
    """Poses of the map worked out in full: magnet, beam, stiffness and energy valley."""
    import dual_catheter_analytic as an
    import dual_catheter_multisolution_mpc as ms
    import dual_catheter_multisolution_study as study
    from dual_catheter_head_map import to_local
    _, routes, _, _ = study.problem(path_name)
    found = []
    for i in chosen:
        z, u = ms.start_state(routes, i)
        beam = ms.Beam(z, u)
        well = ms.mb.energy_well(z, u, reach=0.02)
        found.append({"k": 1e3 * routes.k[i], "a": routes.a[i], "ratio": routes.ratio[i], "magnet": 1e3 * routes.position[i], "dipole": routes.dipole[i],
                      "beam": 1e3 * to_local(beam.shape.nodes), "tip": 1e3 * to_local(beam.shape.tips[0]), "push": np.array(well["push_mm"]), "energy": np.sum(well["energy_uJ"], axis=1)})
    return found


# ---------------------------------------------------------------------------
# 1. One tip position, several poses of the magnet
# ---------------------------------------------------------------------------
def teaser_poses() -> list[dict]:
    """The firmest pose with the magnet beside the head, in front of it and above it, for the tip at the end of `side branch`."""
    import dual_catheter_multisolution_study as study
    _, routes, _, _ = study.problem("side branch")
    p, last = 1e3 * routes.position, routes.slice == len(routes.slices) - 1
    firmest = lambda which: int(np.argmax(np.where(last & which, routes.k, 0.0)))
    middle = np.abs(p[:, 1]) < 16
    return poses_of("side branch", (firmest(p[:, 1] < -60), firmest(middle & (p[:, 0] > 235)), firmest(middle & (p[:, 2] > 100))))


def teaser() -> None:
    found, names, colors = teaser_poses(), "ABC", ("#00664A", "#E69F00", "#B8548F")
    print("teaser:", *(f"k {f['k']:.1f} mN/m, a {f['a']:.2f}, ratio {f['ratio']:.2f}, magnet {np.round(f['magnet'])}, tip {np.round(f['tip'], 2)};" for f in found))
    fig = plt.figure(figsize=(COLUMN, 3.1))
    ax = fig.add_axes([0.0, 0.365, 1.0, 0.635])
    view = View(ax, 40, -95)
    view.head()
    view.beam(found[0]["beam"])
    view.insertion()
    for f, name, does, color, (dx, dy, where) in zip(found, names, ("beside", "in front", "above"), colors, ((34, -14, "left"), (0, -44, "center"), (34, 20, "left"))):
        view.magnet(f["magnet"], f["dipole"], color)
        x, y = view(f["magnet"])
        ax.text(x + dx, y + dy, f"{name}  {does}\n{f['k']:.0f} mN/m", ha=where, va="center", fontsize=8, fontweight="bold", linespacing=1.2, zorder=9)
    tip, middle = view(found[0]["tip"]), view(found[0]["beam"][6])
    for text, place, at, side in (("same tip position", tip, (10, 26), "center"), ("outer catheter", middle, (6, -20), "center"), ("inner catheter", view(found[0]["beam"][20]), (-6, -22), "center"),
                                  ("insertion point", view([0, 0, 0]), (-20, 30), "center")):
        ax.annotate(text, place, xytext=place + at, ha=side, va="center", fontsize=6.8, color=INK, zorder=8, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=2))
    ax.plot(*tip, "o", mfc="white", mec=INNER, ms=4.5, mew=1.2, zorder=7)
    ax.set(xlim=(-290, 25), ylim=(-112, 140))
    view.scale((-275, -104))
    label(ax, "a", "Three poses of the external magnet", 0.02, 0.985, free=True)

    ax = fig.add_axes([0.12, 0.095, 0.80, 0.235])
    for f, name, color in zip(found, names, colors):
        ax.plot(f["push"], f["energy"], color=color, lw=1.8)
        for end in (0, -1):
            if abs(f["push"][end]) < 19:                                   # the beam jumps away before
                ax.plot(f["push"][end], f["energy"][end], "x", color=color, ms=5, mew=1.5)
        x = 9.0 if name == "A" else 20.0
        ax.annotate(name, (x, np.interp(x, f["push"], f["energy"])), xytext=(-5, 4) if name == "A" else (4, 0), textcoords="offset points", color=INK, fontsize=8, fontweight="bold",
                    ha="right" if name == "A" else "left", va="bottom" if name == "A" else "center", annotation_clip=False)
    ax.set(xlim=(-20, 20), ylim=(0, 8), xlabel="inner tip pushed aside by (mm)", ylabel="energy (\u00b5J)")
    label(ax, "b", "Energy that holds the tip in place")
    save(fig, "teaser")


# ---------------------------------------------------------------------------
# 2. The instrument, its model, and the limits
# ---------------------------------------------------------------------------
def instrument(ax) -> None:
    """Both catheters to scale, cut open along their length, and across the outer magnet."""
    import instrument_spec_dual as spec
    size = lambda part: (1e3 * part.outer_diameter_m, 1e3 * part.inner_diameter_m)
    inner, outer, small, ring = size(spec.INNER_SHAFT), size(spec.OUTER_SHAFT), size(spec.INNER_MAGNET), size(spec.OUTER_MAGNET)
    end_outer, end_inner, long_inner, long_outer = 8.5, 17.0, 1e3 * spec.INNER_MAGNET.length_m, 1e3 * spec.OUTER_MAGNET.length_m
    for sign in (-1, 1):
        for (wide, bore), start, stop, color, alpha in ((outer, 0, end_outer, OUTER, 0.75), (inner, 0, end_inner, INNER, 0.75),
                                                        (small, end_inner, end_inner + long_inner, INK, 1), (ring, end_outer, end_outer + long_outer, INK, 1)):
            ax.add_patch(Rectangle((start, bore / 2 if sign > 0 else -wide / 2), stop - start, (wide - bore) / 2, fc=color, ec="white", lw=0.4, alpha=alpha, zorder=3))
    for x, way, name in ((end_inner + long_inner / 2, 1, "$M_i$"), (end_outer + long_outer / 2, -1, "$M_o$")):
        arrow(ax, (x - 1.1 * way, -2.35), (x + 1.1 * way, -2.35), INK, 1.1, 7)
        ax.text(x, -2.6, name, ha="center", va="top", fontsize=8.5)
    for text, x, at, to in (("outer catheter\n3.5 / 2.5", 2.4, 2.4, outer[0] / 2), ("ring 3.5 / 2.5\n\u00d7 1", 7.9, 9.0, ring[0] / 2), ("inner catheter\n1.8 / 1.2", 13.4, 13.4, inner[0] / 2),
                            ("ring 2.0 / 1.2\n\u00d7 2", 18.7, 18.0, small[0] / 2)):
        ax.annotate(text, (at, to), xytext=(x, 2.35), ha="center", va="bottom", fontsize=6.6, linespacing=1.1, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=0))
    centre = np.array([24.6, 0.0])
    for d, color, alpha in ((ring[0], INK, 1), (ring[1], "white", 1), (inner[0], INNER, 0.75), (inner[1], "white", 1)):
        ax.add_patch(Circle(centre, d / 2, fc=color, ec="none", alpha=alpha, zorder=3))
    ax.text(centre[0], 2.35, "across the\nouter ring", ha="center", va="bottom", fontsize=6.6, linespacing=1.1)
    ax.plot([0, 5], [-2.9, -2.9], color=INK, lw=1.4, solid_capstyle="butt")
    ax.text(2.5, -3.1, "5 mm", ha="center", va="top", fontsize=6.5)
    ax.set(xlim=(-0.3, 26.6), ylim=(-4.1, 4.6), aspect="equal")
    ax.axis("off")


def chain(ax) -> None:
    """The discrete beam as it lies in pose A of the first figure, from above, with the loads on it. Beside it, one segment."""
    f, view = teaser_poses()[0], View(ax, 90, 90)
    q, small = view(f["beam"]), dict(ha="center", va="center", fontsize=7, linespacing=1.15)
    thin = dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=3)
    ax.plot(*q[:N_OVERLAP + 1].T, color=OUTER, lw=4.2, solid_capstyle="butt", zorder=3)
    ax.plot(*q[N_OVERLAP:].T, color=INNER, lw=2.2, zorder=3)
    ax.plot(*q.T, "o", color="white", mec=INK, mew=0.6, ms=3, zorder=4)
    ax.plot(*q[0], "s", color=INK, ms=5.5, zorder=5)
    way = lambda a, b: (q[b] - q[a]) / np.linalg.norm(q[b] - q[a])
    for node, d, name, at, weight in ((24, way(23, 24), "$M_i$", (4, 1.5), (3, -5.5)), (14, -way(13, 14), "$M_o$", (-7, 6.5), (0, -6))):
        arrow(ax, q[node] - 1.0 * d, q[node] + 13 * d, INK, 1.5, 9, zorder=6)
        ax.text(*(q[node] + (17 if node == 24 else 9) * d + at), name, ha="center", va="center", fontsize=9, zorder=7)
        ax.plot(*(q[node] + weight), "o", mfc="white", mec=INK, mew=0.8, ms=5.5, zorder=6)                              # the weight points away from the eye
        ax.plot(*(q[node] + weight), "x", color=INK, mew=0.8, ms=3.4, zorder=7)
    ax.annotate("weights $w_i$, $w_o$\n(downwards)", q[24] + (3, -5.5), xytext=q[24] + (34, -15), arrowprops=thin, **small)
    view.magnet(f["magnet"], f["dipole"], "#00664A", zorder=6)
    m = view(f["magnet"])
    ax.text(m[0] - 29, m[1], "external magnet:\nplace $r_s$, moment $m_s$", **{**small, "ha": "right"})
    arrow(ax, m + (-6, -27), q[24] + (9, 15), MUTED, 0.7, 6, ls="--")
    ax.text(m[0] - 34, 0.5 * (m[1] + q[24][1]) - 1, "field $B$, slope $G$", **{**small, "ha": "right"})
    joint = 7                                                              # one bend, and what it moves
    ax.plot(*np.array([q[joint], q[24]]).T, color=MUTED, lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax.annotate("lever $c_i-\\bar p_j$", 0.45 * q[joint] + 0.55 * q[24], xytext=(72, 38), arrowprops={**thin, "shrinkB": 1}, **small)
    ax.annotate("overlap $L_o$: 14 segments,\nstiffness $K_i+K_o$", q[5], xytext=q[5] + (-1, -19), arrowprops=thin, **small)
    ax.annotate("exposed $L_e=L_i-L_o$:\n10 segments, stiffness $K_i$", q[18], xytext=q[18] + (31, -31), arrowprops=thin, **small)
    ax.text(*(q[0] + (1, 8)), "$p_0,R_0$", ha="center", va="center", fontsize=8.5)

    corner, turn, half = np.array([26.0, 84.0]), np.radians(24), 17.0      # one segment, large
    ends = corner - (half, 0), corner + half * np.array([np.cos(turn), np.sin(turn)])
    ax.plot(*np.array([ends[0], corner, ends[1]]).T, color=OUTER, lw=4.2, solid_joinstyle="round", solid_capstyle="butt", zorder=3)
    ax.plot(*np.array([corner, corner + (half, 0)]).T, color=MUTED, lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax.plot(*np.array(ends).T, "o", color="white", mec=INK, mew=0.6, ms=3, zorder=4)
    ax.plot(*corner, "o", color=INK, ms=2.6, zorder=5)
    for place, name, at in ((ends[0], "$p_j$", (0, 7.5)), (corner, "$\\bar p_j$", (0, 8)), (ends[1], "$p_{j+1}$", (3, 7.5))):
        ax.text(*(place + at), name, ha="center", va="center", fontsize=8.5)
    ax.text(corner[0] + 20, corner[1] + 2.0, "$h_ju_j$", ha="left", va="center", fontsize=8.5)
    ax.text(corner[0] + 7, corner[1] - 14.5, "each segment turns in its middle,\nand with it all that lies beyond", **small)
    ax.plot(*np.array([q[joint] + (0, 3), corner - (0, 24)]).T, color=MUTED, lw=0.6, zorder=2)
    ax.set(xlim=(-9, 206), ylim=(-26, 128))


def net(ax) -> None:
    """Where the magnet comes closest to the head: the net of places on which the map is built."""
    import dual_catheter_head_map as hm
    from dual_catheter_paths import GRID, tool_direction
    view = View(ax, 24, 42)
    view.head()
    place = {key: 1e3 * p for key, p in GRID.items()}
    front = {key: view.toward @ ((p - old.HEAD["centre"]) / old.HEAD["semi_axes"] ** 2) > 0 for key, p in place.items()}
    for (i, j), p in place.items():
        for other in ((i + 1, j), (i, j + 1)):
            if other in place:
                near = front[i, j] or front[other]
                view.line([p, place[other]], color=ATTRACT, lw=0.7 if near else 0.4, alpha=0.95 if near else 0.3, zorder=4 if near else 1.5)
    f = teaser_poses()[2]
    view.beam(f["beam"], zorder=3)
    view.insertion()
    tool = tool_direction(f["dipole"])
    view.line([f["magnet"], f["magnet"] - 118 * tool], color="white", lw=4.4, zorder=5, solid_capstyle="butt")
    view.line([f["magnet"], f["magnet"] - 118 * tool], color="#8A8A8F", lw=3.0, zorder=5, solid_capstyle="butt")
    view.magnet(f["magnet"], f["dipole"], "#8A8A8F", zorder=6, alpha=0.75)
    every = view(list(place.values()))
    low, high = every.min(axis=0), every.max(axis=0)
    corner = lambda x, y: every[np.argmax(every @ (x, y))]
    notes = (("insertion point", view([0, 0, 0]), (-130, -8)), (f"{1e3 * hm.HEAD.clearance:.0f} mm from the skin, and\n150 mm from the insertion\npoint or more", corner(-1, 1.2), (-137, 70)),
             ("magnet, held\nfrom above", view(f["magnet"] - 40 * tool), (-34, 113)), ("60 mm below the\ncatheter at most", corner(-1, -1.5), (-137, -100)))
    for text, at, xytext in notes:
        ax.annotate(text, at, xytext=xytext, ha="center", va="center", fontsize=6.8, linespacing=1.15, zorder=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=0, shrinkB=1))
    ax.set(xlim=(-202, high[0] + 4), ylim=(low[1] - 4, max(high[1], 134) + 4))


def wall(ax) -> None:
    """A point of the beam in the wall of a vessel."""
    line = lambda s: np.column_stack([30 * np.sin(s), 30 * np.cos(s) - 30])             # centre line, a bend
    out = lambda s: np.column_stack([np.sin(s), np.cos(s)])
    s, R, r, deep = np.linspace(-0.68, 0.68, 240), 5.0, 1.5, 0.55
    ax.fill(*np.vstack([line(s) + R * out(s), (line(s) - R * out(s))[::-1]]).T, color="#EDF1F5", lw=0, zorder=0)
    for side in (-1, 1):
        ax.plot(*(line(s) + side * R * out(s)).T, color=INK, lw=1.6, zorder=2)
    ax.plot(*line(s).T, color=MUTED, lw=0.7, ls=(0, (6, 2, 1, 2)), zorder=2)
    at = 0.10
    off = (R - r + deep) * np.exp(-((s - at) / 0.42) ** 2) - 1.2 * np.exp(-((s + 0.68) / 0.3) ** 2)
    body = line(s) + off[:, None] * out(s)                                 # the catheter leans on the outside of the bend
    t = np.gradient(body, axis=0)
    n = np.column_stack([-t[:, 1], t[:, 0]]) / np.linalg.norm(t, axis=1)[:, None]
    ax.fill(*np.vstack([body + r * n, (body - r * n)[::-1]]).T, color="#9CC3DF", lw=0, zorder=1)
    ax.plot(*body.T, color=INNER, lw=0.9, zorder=2)
    c, o = line(np.array([at]))[0], out(np.array([at]))[0]
    x = c + (R - r + deep) * o
    ax.plot(*np.array([c, x]).T, color=INK, lw=0.9, zorder=4)
    ax.plot(*c, "o", color=INK, ms=2.6, zorder=5)
    arrow(ax, x, x - 7.0 * o, "#C2185B", 1.6, 9, zorder=6)
    ax.plot(*x, "o", mfc="white", mec=INK, mew=0.9, ms=4, zorder=7)
    small, thin = dict(ha="left", va="center", fontsize=7.5), dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=2)
    ax.annotate("$x_n$", x, xytext=(x[0] + 1.6, 7.6), arrowprops=thin, **small)
    ax.text(c[0] - 0.7, c[1] + 1.7, "$d_n$", ha="right", va="center", fontsize=7.5, zorder=7)
    ax.annotate(r"push $-\psi\prime(\varphi_n)\,n$", c - 8.0 * o + (-0.6, 0), ha="center", va="center", fontsize=7.5, color="#C2185B")
    ax.annotate("centre line $c(s)$", line(np.array([0.5]))[0], xytext=(19.5, -10.6), arrowprops=thin, **{**small, "fontsize": 7})
    ax.annotate("wall, radius $R$", line(np.array([0.5]))[0] + R * out(np.array([0.5]))[0], xytext=(20, 4.4), arrowprops=thin, **{**small, "fontsize": 7})
    ax.annotate("catheter,\nradius $r$", line(np.array([-0.5]))[0] + (0, 0), xytext=(-32, 4.2), arrowprops=thin, **{**small, "fontsize": 7, "linespacing": 1.15})
    ax.text(-34, -12.5, "depth $\\varphi_n=d_n-(R-r)$", **small)
    ax.set(xlim=(-34.5, 36), ylim=(-14.5, 9), aspect="equal")
    ax.axis("off")


def model() -> None:
    fig = plt.figure(figsize=(PAGE, 3.05))
    head = lambda x, y, text: fig.text(x, y, text, fontsize=7.8, fontweight="bold", va="top")
    instrument(fig.add_axes([0.005, 0.635, 0.455, 0.32]))
    head(0.006, 0.99, "(a) The two catheters, cut open, to scale (sizes in mm)")
    chain(fig.add_axes([0.475, 0.345, 0.525, 0.62]))
    head(0.475, 0.99, "(b) The discrete beam and its loads, from above")
    net(fig.add_axes([0.0, 0.0, 0.455, 0.565]))
    head(0.006, 0.622, "(c) Where the magnet comes closest, as in the map")
    wall(fig.add_axes([0.50, 0.0, 0.49, 0.30]))
    head(0.475, 0.325, "(d) A point of the beam at the vessel wall")
    save(fig, "model")


# ---------------------------------------------------------------------------
# 3. The two ways to hold the tip from one place of the magnet
# ---------------------------------------------------------------------------
PULL, PUSH = ATTRACT, "#B8548F"


def meeting(ax) -> None:
    """The directions of the dipole that hold the tip: a line and the unit sphere, cut through the line and the centre."""
    t, small = np.linspace(0, 2 * np.pi, 181), dict(fontsize=7, va="center", linespacing=1.15)
    ax.fill(np.cos(t), np.sin(t), color="#F1F3F6", lw=0, zorder=0)
    ax.plot(np.cos(t), np.sin(t), color=INK, lw=1.0, zorder=2)
    share, half = 0.55, np.sqrt(1 - 0.55**2)
    for x, color, width, style in ((share, INK, 1.3, "-"), (1.0, MUTED, 0.9, (0, (5, 3))), (1.3, MUTED, 0.9, (0, (1.5, 2)))):
        ax.plot([x, x], [-1.22, 1.22], color=color, lw=width, ls=style, zorder=3)
    arrow(ax, (0, 0), (share, 0), INK, 1.1, 7, zorder=4)
    ax.text(0.27, -0.13, "$m_0$", ha="center", **{**small, "fontsize": 8.5})
    for sign, color, name in ((1, PULL, "$d_+$"), (-1, PUSH, "$d_-$")):
        arrow(ax, (0, 0), (share, sign * half), color, 1.8, 9, zorder=5)
        ax.text(0.10, 0.57 * sign, name, ha="center", **{**small, "fontsize": 9})
    ax.plot(0, 0, "o", color=INK, ms=3, zorder=6)
    ax.plot(1, 0, "o", color=INK, ms=4, zorder=6)
    ax.annotate("$A\\,d=b$", (share, 1.12), xytext=(0.06, 1.36), ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=1), **{**small, "fontsize": 8.5})
    ax.text(-0.80, -1.22, "all directions\nof the dipole", ha="center", **small)
    ax.annotate("gate:\n$|m_0|=1$", (1.0, -1.12), xytext=(0.62, -1.5), ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=1), **small)
    ax.annotate("magnet\ntoo weak", (1.3, 1.10), xytext=(1.44, 1.45), ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=1), **small)
    ax.set(xlim=(-1.42, 1.82), ylim=(-1.76, 1.70), aspect="equal")
    ax.axis("off")


def census(ax) -> None:
    """What becomes of both ways at 29,760 random combinations of magnet place, point of a path and outer length, in all settings."""
    parts = (("allowed", ("allowed",)), ("ratio below 0.5", ("ratio below 0.3", "ratio 0.3 to 0.5")), ("out of the robot's reach", ("beyond what the robot can do", "not found")), ("not stable", ("not stable",)))
    y, rows = 0.0, []
    for setup, name in SETTINGS.items():
        d = load("search/census.json", setup)
        ax.text(0, y + 0.62, name, fontsize=7, ha="left", va="center")
        for way, color in (("pull", PULL), ("push", PUSH)):
            values = [(1 - d["too weak"]) * sum(d[way][c] for c in cases) for _, cases in parts] + [d["too weak"]]
            left = 0.0
            for value, shade, ink in zip(values, (color, color, "#D9DCE1", "#AEB4BD", "#5F6670"), ("white", INK, INK, INK, "white")):
                pale = 0.4 if shade == color and left > 0 else 1.0
                ax.barh(y, 100 * value, 0.62, 100 * left, color=shade, alpha=pale, lw=0, zorder=3)
                ax.plot([100 * (left + value)] * 2, [y - 0.33, y + 0.33], color="white", lw=0.9, zorder=4)
                if value > 0.045:
                    ax.text(100 * (left + value / 2), y - 0.02, f"{100 * value:.0f}", fontsize=6.6, ha="center", va="center", color=ink, zorder=5)
                left += value
            ax.text(-1.5, y, way, fontsize=7, ha="right", va="center")
            rows.append((name, way, [round(100 * v, 1) for v in values]))
            y -= 0.76
        y -= 0.55
    print("census:", *rows, sep="\n   ")
    ax.set(xlim=(0, 100), ylim=(y - 0.75, 0.98))
    ax.axis("off")
    names = [("allowed", (PULL, PUSH), 1.0), ("$\\rho<0.5$", (PULL, PUSH), 0.4), ("robot cannot", ("#D9DCE1",), 1.0), ("not stable", ("#AEB4BD",), 1.0), ("magnet too weak", ("#5F6670",), 1.0)]
    for (name, colors, pale), (x, bottom) in zip(names, ((-13, y + 0.38), (24, y + 0.38), (55, y + 0.38), (-13, y - 0.28), (29, y - 0.28))):
        for n, color in enumerate(colors):
            ax.add_patch(Rectangle((x + 5.0 * n / len(colors), bottom - 0.2), 5.0 / len(colors), 0.4, fc=color, alpha=pale, ec="none", clip_on=False, zorder=5))
        ax.text(x + 6.5, bottom, name, fontsize=6.6, ha="left", va="center")


def two_ways() -> None:
    """One place of the magnet with both its ways, how they meet when the magnet is lifted off, and how often each can be used."""
    import dual_catheter_head_map as hm
    fast, away, target, L_outer = paths_module.fast, np.array([np.cos(np.radians(40)), 0.0, np.sin(np.radians(40))]), np.array([0.074, 0.0, 0.0]), 0.050
    centre, grown = np.array(hm.HEAD.centre), np.array(hm.HEAD.semi_axes) + hm.HEAD.clearance
    place = centre + away / np.sqrt(np.sum((away / grown) ** 2))
    shapes = paths_module.NaturalShape(target, L_outer)
    solve = lambda pose: fast.solve(paths_module.MODEL, pose[2].theta, pose[2].u)

    fig = plt.figure(figsize=(PAGE, 2.15))
    head = lambda x, letter, text: fig.text(x, 0.985, f"({letter}) {text}", fontsize=7.8, fontweight="bold", va="top")
    meeting(fig.add_axes([0.0, 0.0, 0.205, 0.90]))
    head(0.004, "a", "Two ways at most")

    now = shapes.poses(place, target)
    for left, pose, name, color in zip((0.203, 0.351), now, ("it pulls", "it pushes"), (PULL, PUSH)):
        shape, ax = solve(pose), fig.add_axes([left, 0.0, 0.152, 0.90])
        view = View(ax, 0, 90)
        view.head()
        view.beam(1e3 * hm.to_local(shape.nodes))
        view.insertion()
        view.magnet(1e3 * place, pose[0], color)
        ax.text(98, -98, f"{name}\n$k$ = {1e3 * shape.tip_stiffness:.0f} mN/m\n$\\rho$ = {shape.ratios[0]:.2f}, $a$ = {shape.alignment:+.2f}".replace("-", "\u2212"), fontsize=7, ha="center", va="top", linespacing=1.3)
        ax.set(xlim=(-12, 252), ylim=(-150, 136))
        print(f"two ways, {name}: k {1e3 * shape.tip_stiffness:.1f} mN/m, ratio {shape.ratios[0]:.2f}, a {shape.alignment:+.2f}, inner length {1e3 * pose[1]:.1f} mm, dipole {np.round(pose[0], 2)}; magnet {np.round(1e3 * place)}, |m0| {shapes.two_ways(place)[1][0]:.2f}")
    head(0.209, "b", "Both ways from one place")

    rows = []
    for lift in np.arange(0.0, 0.08, 0.0005):                              # carry both on while the magnet goes away
        there = place + lift * away
        now = [paths_module.hold_tip(there, pose[0], pose[1], L_outer, pose[2].u, target, 15) for pose in now]
        if None in now or now[0][0] @ now[1][0] > np.cos(np.radians(3)):
            break
        rows.append((shapes.two_ways(there)[1][0], 1e3 * lift, *(v for pose in now for v in (solve(pose).alignment, 1e3 * solve(pose).tip_stiffness, solve(pose).ratios[0]))))
    rows = np.array(rows)
    ax = fig.add_axes([0.553, 0.19, 0.088, 0.66])
    ax.plot(rows[:, 1], rows[:, 2], color=PULL, lw=1.9)
    ax.plot(rows[:, 1], rows[:, 5], color=PUSH, lw=1.9)
    end = rows[-1, 1], 0.5 * (rows[-1, 2] + rows[-1, 5])
    ax.plot(*end, "o", color=INK, ms=4.5, zorder=6)
    print("   lifted off, they meet after {:.1f} mm at |m0| {:.2f}, k {:.0f}, ratio {:.2f}, a {:.2f}".format(rows[-1, 1], rows[-1, 0], rows[-1, 3], rows[-1, 4], end[1]))
    ax.annotate("gate", end, xytext=(-5, 0), textcoords="offset points", fontsize=7, ha="right", va="center")
    ax.set(xlabel="lifted off by (mm)", ylabel="alignment $a$", ylim=(-1, 1.05), xlim=(0, 1.08 * end[0]))
    ax.set_yticks([-1, -0.5, 0, 0.5, 1], ["\u22121", "\u22120.5", "0", "0.5", "1"])
    head(0.512, "c", "They meet")

    ax = fig.add_axes([0.691, 0.19, 0.088, 0.66])
    for setup, name, style in (("50mm", "strong", "-"), ("30mm", "small", (0, (4, 1.5)))):
        apart, most = np.array([(r["apart_mm"], r["most"]) for r in load("search/neutral.json", setup) if r["apart_mm"] <= 20]).T
        ax.plot(apart, most, color=INK, lw=1.6, ls=style)
        ax.text(*((8.2, 5.4) if name == "strong" else (14.4, 0.52)), name, fontsize=7, ha="center", va="center")
        print(f"   turning the {name} magnet moves the tip least with the rings {apart[most.argmin()]:.1f} mm apart: {most.min():.2f} mm, at 20 mm {most[-1]:.1f} mm")
    ax.set(xlabel="$L_e$ (mm)", ylabel="tip moved by turning (mm)", yscale="log", ylim=(0.05, 12), xlim=(0, 20))
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.set_xticks([0, 5, 10, 15, 20], ["0", "5", "10", "15", ""])
    ax.minorticks_off()
    head(0.650, "d", "Switched off")

    census(fig.add_axes([0.820, 0.02, 0.177, 0.88]))
    head(0.789, "e", "How often (%)")
    save(fig, "two_ways")


# ---------------------------------------------------------------------------
# 4. How a snap comes about
# ---------------------------------------------------------------------------
def snap() -> None:
    runs, driven = load("compare/random 11 any 3.json")["runs"], {r["controller"]: r for r in load("equilibria.json")["runs"]}
    lost, safe, places = runs["inverse Jacobian"], runs["multi-solution MPC"], driven["inverse Jacobian"]["places"]
    first, limit = lost["snaps"][0]["step"], paths_module.MIN_RATIO
    dark, blue, ridge, other = CONTROLLERS["inverse Jacobian"], CONTROLLERS["multi-solution MPC"], "#D55E00", ATTRACT
    print(f"snap: at {0.1 * first:.1f} s by {lost['snaps'][0]['jump_mm']:.1f} mm; largest tip error until one step before {max(lost['error_mm'][old.ms.SETTLED:first]):.3f} mm; "
          f"ratio below {limit} from {0.1 * next(n for n, r in enumerate(lost['stiffness_ratio']) if r < limit):.1f} s; smallest ratio of the multi-solution MPC {min(safe['stiffness_ratio']):.2f}")
    fig = plt.figure(figsize=(COLUMN, 2.35))
    ax = fig.add_axes([0.125, 0.665, 0.86, 0.265])
    t, until, end = 0.1 * np.arange(len(lost["stiffness_ratio"])), first + 1, first + 30
    ax.plot(t[:until], lost["stiffness_ratio"][:until], color=dark, lw=1.6)
    ax.plot(t[first], lost["stiffness_ratio"][first], "x", color=dark, ms=6, mew=1.6, zorder=5)
    ax.plot(t[:end], safe["stiffness_ratio"][:end], color=blue, lw=2.0)
    ax.axhline(limit, color=MUTED, lw=0.9, ls=(0, (5, 3)))
    ax.text(t[end - 1], limit - 0.02, "limit in the plans", ha="right", va="top", fontsize=6.8, color=MUTED)
    ax.text(t[first] + 0.2, 0.075, f"snap, by {lost['snaps'][0]['jump_mm']:.0f} mm", va="center", fontsize=7)
    ax.text(0.45 * t[first], safe["stiffness_ratio"][int(0.45 * first)] - 0.08, "multi-solution MPC", fontsize=7, ha="left", va="top")
    ax.text(0.42 * t[first], 0.13, "inverse Jacobian", fontsize=7, ha="center")
    ax.set(xlim=(0, t[end - 1]), ylim=(0, 1.0), xlabel="time (s)", ylabel=r"stiffness ratio $\rho$")
    ax.set_yticks([0, 0.5, 1.0])
    label(ax, "a", "The ratio falls long before the snap")

    near = [p for p in places if first - 14 <= p["step"] <= first]
    height, start = lambda shape: shape["tip_mm"][2], 0.1 * near[0]["step"]
    ax = fig.add_axes([0.125, 0.125, 0.36, 0.33])
    ax.plot([0.1 * p["step"] for p in near], [height(p["stable"][0]) for p in near], color=dark, lw=1.8)
    ax.plot(*np.array([(0.1 * p["step"], height(q)) for p in near for q in p["stable"][1:]]).T, "o", color=other, ms=4.5, mec="white", mew=0.5)
    ax.plot(*np.array([(0.1 * p["step"], height(q)) for p in near for q in p["saddles"] if q["energy_uJ"] < 5]).T, "o", mfc="white", mec=ridge, mew=1.2, ms=4)
    arrow(ax, (0.1 * first + 0.09, 8.4), (0.1 * first + 0.09, -11.6), dark, 1.1, 7, ls="-")
    ax.text(start + 0.02, -9.6, "other\nstable\nshape", fontsize=6.8, va="center", ha="left", linespacing=1.1)
    ax.text(start + 0.46, 2.6, "ridge", fontsize=6.8, va="center", ha="right")
    ax.text(start, 11.4, "its own shape", fontsize=6.8, va="center", ha="left")
    ax.set(xlim=(start - 0.04, 0.1 * first + 0.2), ylim=(-15.5, 14), xlabel="time (s)", ylabel="height of the tip (mm)")
    label(ax, "b", "All shapes")

    ax = fig.add_axes([0.655, 0.125, 0.33, 0.33])
    barrier = np.array([(0.1 * p["step"], 1e3 * p["barrier_uJ"]) for p in near if p["barrier_uJ"] is not None])
    ax.plot(*barrier.T, "o-", color=ridge, lw=1.5, ms=4, mec="white", mew=0.5)
    for n in (0, 5, 8, 10):
        ax.annotate(f"{barrier[n, 1]:.0f}" if barrier[n, 1] > 0.95 else f"{barrier[n, 1]:.1g}", barrier[n], xytext=(4, 1) if n < 10 else (-5, -1), textcoords="offset points", fontsize=6.8, ha="left" if n < 10 else "right")
    ax.set(yscale="log", xlim=(barrier[0, 0] - 0.08, 0.1 * first + 0.12), ylim=(0.002, 200), xlabel="time (s)", ylabel="energy barrier (nJ)")
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    label(ax, "c", "What holds it")
    print("   barrier (nJ):", dict(np.round(barrier, 4)))
    save(fig, "snap")


# ---------------------------------------------------------------------------
# 5. What the multi-solution MPC sees at the start of `down`
# ---------------------------------------------------------------------------
FIRM = LinearSegmentedColormap.from_list("firm", ["#FBFAF5", "#CFE5D6", "#6FB796", "#1B7F5C", "#003D2B"])
VALLEY = LinearSegmentedColormap.from_list("valley", ["#F7FBFF", "#9CC3DF", "#2F6C9E", "#0B2E4F"])
PLAN = {"A": CONTROLLERS["multi-solution MPC"], "B": "#3D3D3D", "C": PUSH}
OUTLINE = [withStroke(linewidth=3.2, foreground="white")]


def unrolled(places) -> np.ndarray:
    """Places round the head, in mm, on a flat map around the crown, as one sees them when looking forward along the catheter: the distance from the
    middle is the angle from the crown."""
    q = (np.atleast_2d(np.asarray(places, float)) - old.HEAD["centre"]) / old.HEAD["semi_axes"]
    side = np.linalg.norm(q[:, 1:], axis=1)
    return np.degrees(np.arctan2(side, q[:, 0]))[:, None] * q[:, 1:] / np.maximum(side, 1e-9)[:, None]


def landscape(ax, routes, now) -> None:
    """The firmest pose that holds the tip from each place of the magnet, at one moment, as the map has it."""
    from dual_catheter_paths import GRID
    place_of = {tuple(np.round(1e3 * p, 2)): key for key, p in GRID.items()}
    best = {}
    for p, k in zip(routes.position[routes.slice == now], routes.k[routes.slice == now]):
        key = place_of[tuple(np.round(1e3 * p, 2))]
        best[key] = max(best.get(key, 0.0), 1e3 * k)
    flat, cells, values = {key: unrolled(1e3 * p)[0] for key, p in GRID.items()}, [], []
    for i, j in GRID:
        corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        if all(c in GRID for c in corners):
            there = [best[c] for c in corners if c in best]
            cells.append([flat[c] for c in corners])
            values.append(np.mean(there) if len(there) >= 2 else np.nan)
    ax.add_collection(PolyCollection(cells, array=np.ma.masked_invalid(values), cmap=FIRM, norm=LogNorm(2, 100), edgecolors="face", linewidths=0.3, zorder=1))
    ax.add_collection(PolyCollection([c for c, v in zip(cells, values) if np.isnan(v)], facecolors="none", edgecolors="#D5D9DF", linewidths=0.4, zorder=0.5))
    every = np.array(list(flat.values()))
    ax.plot(0, 0, "+", color=MUTED, ms=5, mew=0.8, zorder=2)
    ax.set(xlim=(every[:, 0].min() - 3, every[:, 0].max() + 3), ylim=(every[:, 1].min() - 3, every[:, 1].max() + 3), aspect="equal")
    ax.axis("off")


def plans() -> None:
    import dual_catheter_multisolution_mpc as ms
    import dual_catheter_multisolution_study as study
    from dual_catheter_head_map import AXES
    name, start = "down", ("any", 1)
    found = {letter: p for letter, p in zip("ABC", [p for p in load("equilibria.json")["predictions"] if p["path"] == name])}
    for letter, p in found.items():
        print(f"plan {letter} ({p['name']}): cost {p['cost']:.2f}, ends with {1e3 * p['k'][-1]:.1f} mN/m, a {p['alignment'][-1]:+.2f}, magnet {np.round(p['magnet_mm'][-1])}")
    fig = plt.figure(figsize=(PAGE, 2.95))

    path, routes, _, _ = study.problem(name)
    until = found["A"]["steps"][-1]
    for n, step in enumerate((1, until // 2, until)):
        ax = fig.add_axes([0.004 + 0.150 * n, 0.555, 0.144, 0.345])
        landscape(ax, routes, int(np.abs(routes.slices - path.travelled[step]).argmin()))
        for letter, p in found.items():
            q = unrolled(p["magnet_mm"])
            gone = np.searchsorted(p["steps"], step, side="right")
            ax.plot(*q[:gone].T, color=PLAN[letter], lw=1.7, path_effects=OUTLINE, zorder=5)
            if n:
                ax.plot(*q[gone - 1], "o", color=PLAN[letter], ms=5, mec="white", mew=0.8, zorder=7)
                away = {"A": (-9, -1), "B": (8, -5), "C": (8, 4)}[letter]
                ax.annotate(letter, q[gone - 1], xytext=away, textcoords="offset points", fontsize=8.5, fontweight="bold", color=PLAN[letter], ha="center", va="center",
                            path_effects=[withStroke(linewidth=2.4, foreground="white")], zorder=8)
        if n == 0:
            ax.plot(*unrolled(found["A"]["magnet_mm"][0])[0], "o", color=INK, ms=5, mec="white", mew=0.8, zorder=7)
            for text, x, y in (("above", 0, ax.get_ylim()[1]), ("left", 0.72 * ax.get_xlim()[0], ax.get_ylim()[0] - 2), ("right", 0.72 * ax.get_xlim()[1], ax.get_ylim()[0] - 2)):
                ax.text(x, y, text, fontsize=6.6, color=MUTED, ha="center", va="bottom" if x == 0 else "top")
        ax.set_title(("now", f"after {0.1 * step:.0f} s", f"after {0.1 * step:.0f} s")[n], fontsize=7, fontweight="normal", loc="center", y=-0.13, va="top")
    bar = fig.colorbar(ScalarMappable(LogNorm(2, 100), FIRM), cax=fig.add_axes([0.462, 0.560, 0.010, 0.330]), ticks=[2, 5, 10, 20, 50, 100])
    bar.ax.set_yticklabels(["2", "5", "10", "20", "50", "100"])
    bar.ax.minorticks_off()
    bar.outline.set_visible(False)
    bar.set_label("tip stiffness (mN/m)", labelpad=2)
    fig.text(0.004, 0.985, "(a) The map around the crown: how firmly the tip can be held", fontsize=7.8, fontweight="bold", va="top")

    ax = fig.add_axes([0.560, 0.460, 0.440, 0.510])
    view = View(ax, 10, 66)
    view.head()
    view.insertion()
    line = old.path_points(old.tip_paths()[name])[0]
    view.beam(poses_of(name, [study.start_pose(name, start)])[0]["beam"], zorder=4, plain=True)
    view.line(line, color=INK, lw=2.2, zorder=5)
    for letter, p in found.items():
        magnet = np.array(p["magnet_mm"])
        view.line(magnet, color=PLAN[letter], lw=1.8, zorder=6)
        q = view(magnet)
        view.magnet(magnet[-1], AXES @ ms.magnet(np.array(p["end"]["z"][:6]))[1], PLAN[letter], zorder=8, alpha=0.5)
        ax.annotate(f"{letter}: {holds(p)},\n{1e3 * p['k'][-1]:.{0 if p['k'][-1] > 9.5e-3 else 1}f} mN/m", q[-1], xytext={"A": (17, -6), "B": (17, 0), "C": (17, 8)}[letter], textcoords="offset points", fontsize=7.5,
                    fontweight="bold", ha="left", va="center", color=PLAN[letter], linespacing=1.15, zorder=9)
    start = view(found["A"]["magnet_mm"][0])
    ax.plot(*start, "o", color=INK, ms=5, mec="white", mew=0.8, zorder=9)
    ax.annotate("start", start, xytext=(-9, 3), textcoords="offset points", fontsize=7, ha="right", va="center", zorder=9)
    ax.annotate("path of the tip", view(line[200]), xytext=(-34, -26), textcoords="offset points", fontsize=7, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=2))
    ax.autoscale_view()
    fig.text(0.560, 0.985, "(b) The plans of the magnet around the head", fontsize=7.8, fontweight="bold", va="top")

    until = 0.1 * until
    ax = fig.add_axes([0.045, 0.094, 0.13, 0.275])
    for n, (letter, p) in enumerate(found.items()):
        ax.barh(n, p["cost"], height=0.55, color=PLAN[letter])
        ax.annotate(f"{p['cost']:.1f}", (p["cost"], n), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, fontweight="bold")
    ax.set_yticks(range(len(found)), list(found), fontsize=8.5, fontweight="bold")
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 1.25 * max(p["cost"] for p in found.values())), ylim=(len(found) - 0.45, -0.55), xlabel="cost of the whole path")
    ax.grid(axis="y", visible=False)
    label(ax, "c", "Cost")

    ax = fig.add_axes([0.238, 0.094, 0.165, 0.275])
    for letter, p in found.items():
        ax.plot(0.1 * np.array(p["steps"]), 1e3 * np.array(p["k"]), color=PLAN[letter], lw=1.8)
        ax.annotate(letter, (until, 1e3 * p["k"][-1]), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5, fontweight="bold", color=PLAN[letter], annotation_clip=False)
    ax.set(xlim=(0, until), yscale="log", ylim=(5, 40), xlabel="time ahead (s)", ylabel="mN/m")
    ax.set_yticks([5, 10, 20, 40], ["5", "10", "20", "40"])
    ax.minorticks_off()
    label(ax, "d", "Predicted tip stiffness")

    for n, (letter, p) in enumerate(found.items()):
        ax = fig.add_axes([0.490 + 0.148 * n, 0.094, 0.135, 0.275])
        steps, push = 0.1 * np.array([q["step"] for q in p["places"]], float), np.linspace(-20, 20, 81)
        energy = np.array([np.interp(push, q["push_mm"], q["energy_uJ"], left=np.nan, right=np.nan) for q in p["places"]])
        mesh = ax.pcolormesh(steps, push, energy.T, cmap=VALLEY, norm=PowerNorm(0.5, 0, 12), shading="gouraud", rasterized=True)
        ax.contour(steps, push, energy.T, levels=[1], colors="white", linewidths=1.3)
        ax.axhline(0, color=INK, lw=0.9)
        ax.grid(False)
        ax.set(xlim=(steps[0], until), ylim=(-20, 20), xlabel="time ahead (s)")
        ax.set_yticks([-20, -10, 0, 10, 20], ["\u221220", "\u221210", "0", "10", "20"] if n == 0 else [])
        if n == 0:
            ax.set_ylabel("tip pushed aside (mm)", labelpad=0)
        label(ax, "efg"[n], f"Valley of {letter}" if n == 0 else f"of {letter}")
    bar = fig.colorbar(mesh, cax=fig.add_axes([0.932, 0.094, 0.010, 0.275]), ticks=[0, 1, 3, 6, 12])
    bar.outline.set_visible(False)
    bar.set_label("energy (\u00b5J)", labelpad=2)
    save(fig, "plans")


def holds(plan) -> str:
    """What the magnet does to the tip at the end of a plan."""
    a = plan["alignment"][-1]
    return "attracts" if a > 0.5 else "repels" if a < -0.5 else "turns"


# ---------------------------------------------------------------------------
# 6. What the five controllers really do, from the same start
# ---------------------------------------------------------------------------
def legend(fig, y, reference=False, **kw) -> None:
    handles = [Line2D([], [], color=color, lw=2.0 if c == "multi-solution MPC" else 1.4, label=SHORT[c]) for c, color in CONTROLLERS.items()]
    if reference:
        handles += [Line2D([], [], color=BAND, lw=5, label="reference"), Line2D([], [], color=MUTED, marker="x", ls="", ms=4.5, mew=1.3, label="snap")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(handles), columnspacing=1.2, handletextpad=0.5, borderaxespad=0.2, **kw)


def loops() -> None:
    fig = plt.figure(figsize=(PAGE, 3.2))
    rows = (("side branch any 0", "50mm", 1, (70, 114), (29, -32), "Side branch"), ("down any 1", "30mm_weightless", 2, (99, 114), (-17.5, 3.3), "Down, balanced"))
    for n, (name, setup, across, x, y, title) in enumerate(rows):
        data, low = load(f"compare/{name}.json", setup), 0.612 - 0.470 * n
        line, _ = old.path_points(old.tip_paths()[data["path"]])
        ax = fig.add_axes([0.0, low - 0.062, 0.31, 0.402])
        view = View(ax, *((40, -60) if n == 0 else (10, 66)))
        view.head()
        view.insertion()
        best = data["runs"]["multi-solution MPC"]
        view.beam(best["beam_mm"][-1], zorder=4, plain=True)
        for c, color in CONTROLLERS.items():
            magnet, last = np.array(data["runs"][c]["magnet_mm"]), c == "multi-solution MPC"
            view.line(magnet, color=color, lw=2.0 if last else 1.2, zorder=6 if last else 5)
            ax.plot(*view(magnet[-1]), "o", color=color, ms=4.5, mec="white", mew=0.7, zorder=8)
        view.magnet(np.array(best["magnet_mm"][-1]), np.array(best["dipole"][-1]), CONTROLLERS["multi-solution MPC"], zorder=6.5, alpha=0.45, size=50 if setup == "50mm" else 30)
        ax.plot(*view(best["magnet_mm"][0]), "o", color=INK, ms=4.5, mec="white", mew=0.7, zorder=9)
        ax.autoscale_view()
        fig.text(0.004, low + 0.348, f"({'ae'[n]}) {title}: path of the magnet", fontsize=7.8, fontweight="bold", va="bottom")

        ax = fig.add_axes([0.350, low, 0.165, 0.330])
        ax.plot(line[:, 0], line[:, across], color=BAND, lw=7, solid_capstyle="round", zorder=2)
        for c, color in CONTROLLERS.items():
            tip, last = np.array(data["runs"][c]["tip_mm"]), c == "multi-solution MPC"
            ax.plot(tip[:, 0], tip[:, across], color=color, lw=1.6 if last else 0.9, zorder=4 if last else 3)
        ax.set(xlim=x, ylim=y, aspect="equal", xlabel="$x$ (mm)")
        ax.set_ylabel("$y$ (mm)" if across == 1 else "$z$ (mm)", labelpad=0)
        ax.set_title(f"({'bf'[n]}) Tip, " + ("from above" if across == 1 else "from the right"))
        ax.annotate("reference", line[250, [0, across]], xytext=(-9, 8) if n == 0 else (15, 6), textcoords="offset points", ha="right" if n == 0 else "left", va="center", fontsize=6.8,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=2))

        for m, (key, scale, limits, what, ticks) in enumerate((("k", 1e3, (0.7, 170), "Tip stiffness (mN/m)", [1, 3, 10, 30, 100]), ("stiffness_ratio", 1.0, (0, 1), r"Stiffness ratio $\rho$", [0, 0.25, 0.5, 0.75, 1.0]))):
            ax = fig.add_axes([0.572 + 0.228 * m, low, 0.190, 0.330])
            for c, color in CONTROLLERS.items():
                run, last = data["runs"][c], c == "multi-solution MPC"
                v = scale * np.array(run[key], float)
                ax.plot(0.1 * np.arange(len(v)), v, color=color, lw=1.8 if last else 1.1, zorder=4 if last else 3)
                at = [q["step"] for q in run["snaps"]]                    # on the axis if the value is too small for it
                ax.plot(0.1 * np.array(at), np.maximum(v[at], limits[0]), "x", color=color, ms=5, mew=1.4, zorder=9, clip_on=False)
            ax.set(xlim=(0, 24), ylim=limits, xlabel="time (s)", yscale="log" if m == 0 else "linear")
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
            ax.set_xticks([0, 5, 10, 15, 20])
            if m == 1:
                ax.axhline(paths_module.MIN_RATIO, color=MUTED, lw=0.9, ls=(0, (5, 3)), zorder=2)
            ax.set_title(f"({'cdgh'[2 * n + m]}) {what}")
            if m == 0:
                print(title, {c: (round(1e3 * r["k"][-1], 1), f"{len(r['snaps'])} snaps", f"lowest ratio {min(r['stiffness_ratio']):.2f}", f"off by {max(r['error_mm'][old.ms.SETTLED:]):.2f} mm") for c, r in data["runs"].items()})
                for value in ([110, 3] if n == 0 else [28.7, 9.4, 1.0]):
                    ax.text(23.8, value * (1.13 if value > 5 or n else 1.5), f"{value:.0f}" if value > 9.5 else f"{value:.{1 if value > 5 else 0}f}", ha="right", va="bottom", fontsize=7, fontweight="bold" if value > 20 else "normal")
    legend(fig, -0.018, reference=True)
    save(fig, "loops")


# ---------------------------------------------------------------------------
# 7. The designed paths, one in each panel
# ---------------------------------------------------------------------------
def paths() -> None:
    """The reference as a wide band with its shadow on the floor, and on it the real tip with our controller and with the inverse Jacobian."""
    fig = plt.figure(figsize=(PAGE, 1.7))
    floor, box, axes = -18, ((70, 120), (-30, 30)), []
    for n, (name, title) in enumerate((("down any 0", "Down"), ("side branch any 0", "Side branch"), ("S-bend any 0", "S-bend"), ("loop any 0", "Loop"))):
        data = load(f"compare/{name}.json", "30mm")
        path = old.tip_paths()[data["path"]]
        line, dots = old.path_points(path)
        ax = fig.add_axes([0.25 * n, 0.09, 0.25, 0.83])
        view = View(ax, 28, 62)
        for x in np.arange(box[0][0], box[0][1] + 1, 10):
            view.line([(x, box[1][0], floor), (x, box[1][1], floor)], color=GRID, lw=0.6, zorder=0)
        for y in np.arange(box[1][0], box[1][1] + 1, 10):
            view.line([(box[0][0], y, floor), (box[0][1], y, floor)], color=GRID, lw=0.6, zorder=0)
        shadow = np.column_stack([line[:, :2], np.full(len(line), floor)])
        view.line(shadow, color="#DADADA", lw=2.2, zorder=1)
        for p in dots[::2]:
            view.line([p, (p[0], p[1], floor)], color="#DADADA", lw=0.6, zorder=1)
        view.line(line, color=BAND, lw=6.5, solid_capstyle="round", zorder=2)
        runs = data["runs"]
        view.line(runs["inverse Jacobian"]["tip_mm"], color=CONTROLLERS["inverse Jacobian"], lw=0.6, alpha=0.7, zorder=3)
        view.line(runs["multi-solution MPC"]["tip_mm"], color=CONTROLLERS["multi-solution MPC"], lw=1.6, zorder=4)
        ax.plot(*view(line[0]), "o", color="white", mec=CONTROLLERS["multi-solution MPC"], mew=1.1, ms=4, zorder=5)
        ax.plot(*view(line[-1]), "o", color=CONTROLLERS["multi-solution MPC"], mec="white", mew=0.7, ms=5, zorder=5)
        snaps = [len(runs[c]["snaps"]) for c in ("inverse Jacobian", "multi-solution MPC")]
        errors = [max(runs[c]["error_mm"][old.ms.SETTLED:]) for c in ("inverse Jacobian", "multi-solution MPC")]
        print(f"paths: {title}: {path.length * 1e3:.0f} mm; snaps {snaps}; largest tip error {errors[0]:.2f} and {errors[1]:.3f} mm")
        fig.text(0.25 * n + 0.012, 0.985, f"({'abcd'[n]}) {title}", fontsize=7.8, fontweight="bold", va="top")
        corners = view([(x, y, z) for x in box[0] for y in box[1] for z in (floor, 14)])                 # a tip that jumps out of the box is cut off
        ax.set(xlim=(corners[:, 0].min() - 2, corners[:, 0].max() + 2), ylim=(corners[:, 1].min() - 2, corners[:, 1].max() + 2))
    fig.legend(handles=[Line2D([], [], color=BAND, lw=5, label="reference"), Line2D([], [], color=CONTROLLERS["multi-solution MPC"], lw=1.6, label="tip, multi-solution MPC"),
                        Line2D([], [], color=CONTROLLERS["inverse Jacobian"], lw=0.8, label="tip, inverse Jacobian"), Line2D([], [], color="#DADADA", lw=2.2, label="shadow on the floor (squares of 10 mm)")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, columnspacing=1.6, handletextpad=0.5, borderaxespad=0.1)
    save(fig, "paths")


# ---------------------------------------------------------------------------
# 8. All 100 runs in each setting
# ---------------------------------------------------------------------------
def runs() -> None:
    """How firmly the tip is held at the end of every run, in all settings; how many runs lose it, and how many end firm."""
    fig, rng = plt.figure(figsize=(PAGE, 2.0)), np.random.default_rng(0)
    for m, (setup, title) in enumerate(SETTINGS.items()):
        data = [json.loads(f.read_text()) for f in sorted((results(setup) / "compare").glob("*.json"))]
        ends = {c: [(d, old.outcome(d["runs"][c])) for d in data] for c in CONTROLLERS}
        best = {name: max([o["k"] for c in CONTROLLERS for d, o in ends[c] if d["path"] == name and not (o["lost"] or o["snapped"])]) for name in {d["path"] for d in data}}
        ax = fig.add_axes([0.118 + 0.2225 * m, 0.245, 0.152, 0.630])
        for n, (c, color) in enumerate(CONTROLLERS.items()):
            share = lambda bad: np.array([min(1.0, np.nan_to_num(o["k"] / best[d["path"]])) for d, o in ends[c] if (o["lost"] or o["snapped"]) == bad])
            good, bad = share(False), share(True)
            ax.plot(100 * good, n + rng.uniform(-0.34, 0.10, len(good)), "o", color=color, ms=3.2, mec="white", mew=0.35, alpha=0.9)
            ax.plot(100 * bad, n + rng.uniform(0.22, 0.34, len(bad)), "x", color=color, ms=3.2, mew=0.9)
            ax.plot([100 * np.median(good)] * 2, [n - 0.42, n + 0.18], color=INK, lw=1.8, solid_capstyle="butt")
            firm = 100 * np.sum(good >= 0.9) / len(data)
            for x, number, bold in ((1.10, 100 * len(bad) / len(data), len(bad) > 0), (1.30, firm, False)):
                ax.annotate(f"{number:.0f}", (x, n), xycoords=("axes fraction", "data"), fontsize=7.6, fontweight="bold" if bold else "normal", color=INK, ha="center", va="center")
            print(f"runs: {title}: {c}: {len(bad)} of {len(data)} snapped or lost, median of the others {100 * np.median(good):.0f} %")
            print(f"      firm: {firm:.0f}")
        for x, word in ((1.10, "lost"), (1.30, "firm")):
            ax.annotate(word, (x, -0.62), xycoords=("axes fraction", "data"), fontsize=6.8, color=MUTED, ha="center", va="bottom")
        ax.set_yticks(range(len(CONTROLLERS)), [SHORT[c].replace("Linear MPC, stability", "Linear MPC,\nstability").replace("NMPC, one solution", "NMPC,\none solution").replace("Multi-solution MPC", "Multi-solution\nMPC (ours)")
                                                .replace("Inverse Jacobian", "Inverse\nJacobian") for c in CONTROLLERS] if m == 0 else [], color=INK)
        ax.set(xlim=(-2, 103), ylim=(4.55, -0.55), xlabel="final stiffness (% of the best)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"({'abcd'[m]}) {title.replace(' magnet', '')}", pad=9)
    fig.legend(handles=[Line2D([], [], color=MUTED, marker="o", ls="", ms=3.8, label="tip held"), Line2D([], [], color=MUTED, marker="x", ls="", ms=3.8, mew=1.1, label="lost: snapped, or over 1 mm off"),
                        Line2D([], [], color=INK, lw=1.8, label="median of the runs that hold the tip")], loc="lower center", bbox_to_anchor=(0.55, -0.012), ncol=3, columnspacing=1.6, handletextpad=0.4, borderaxespad=0.1)
    save(fig, "runs")


# ---------------------------------------------------------------------------
# 9. A beam that is not the one in the model
# ---------------------------------------------------------------------------
LEVEL_NAME = {"none": "No learning", "offset": "Offset", "offset + dJ": "Offset + Jacobian", "parameters + offset": "Parameters + offset", "all": "All three"}
FREE = "parameters", "feed", "softer"                    # errors of the beam without a vessel around it


def group_of(d) -> int:
    """0 without a vessel, 1 in one that the model does not know, 2 in one that it knows."""
    return 0 if d["truth_name"] in FREE else 1 + bool(d["vessel_known"])


def strip(ax, values, y, color, low, thick=0.055, text=None) -> None:
    values = np.nan_to_num(np.array(values, float), nan=old.LOST)
    ax.plot(np.maximum(values, low), y + np.linspace(-thick, thick, len(values)), "o", color=color, ms=3, mec="white", mew=0.35, alpha=0.9, zorder=3)
    ax.plot([np.median(values)] * 2, [y - 1.5 * thick, y + 1.5 * thick], color=INK, lw=1.5, zorder=4, solid_capstyle="butt")


def learning() -> None:
    every = [d for name in ("designed", "random", "softer") for d in old.adapt_runs(name)]
    runs, replays = [d for d in every if "level" in d], [d for d in every if "levels" in d]
    groups = "no vessel", "vessel not\nin the model", "vessel in\nthe model"
    fig = plt.figure(figsize=(PAGE, 2.0))

    ax = fig.add_axes([0.0, 0.185, 0.275, 0.720])                          # which runs are lost, in all settings; its rows are the legend
    ax.set(xlim=(0, 10), ylim=(6.1, -0.45))
    ax.axis("off")
    for x, word in ((6.05, "strong"), (8.85, "small")):
        ax.text(x, 0.0, word, ha="center", va="center", fontsize=7, color=MUTED)
        ax.plot([x - 1.15, x + 1.15], [0.42, 0.42], color=MUTED, lw=0.5)
    for s, setup in enumerate(SETTINGS):
        x = 5.5 + 1.25 * s + 0.2 * (s > 1)
        ax.text(x, 0.85, "bal." if "weightless" in setup else "weight", ha="center", va="center", fontsize=7, color=MUTED)
        found = [json.loads(f.read_text()) for f in sorted((results(setup) / "adapt").glob("*.json"))]
        for m, level in enumerate(LEVELS):
            mine = [d["run"] for d in found if d.get("level") == level]
            lost = sum("failed" in r or max(r["error_mm"][old.ms.SETTLED:]) > 5.0 for r in mine)
            print(f"learning: {setup} {level}: {lost} of {len(mine)} lost")
            ax.text(x, 1.75 + 0.92 * m, f"{lost}" if len(mine) == 60 else "...", ha="center", va="center", fontsize=8, fontweight="bold" if lost else "normal")
    for m, (level, color) in enumerate(LEVELS.items()):
        ax.plot([0.1, 0.65], [1.75 + 0.92 * m] * 2, color=color, lw=1.5)
        ax.plot(0.375, 1.75 + 0.92 * m, "o", color=color, ms=4.2, mec="white", mew=0.5)
        ax.text(0.95, 1.75 + 0.92 * m, LEVEL_NAME[level].replace("Parameters", "Param."), ha="left", va="center", fontsize=7.3)
    fig.text(0.004, 0.985, "(a) Runs lost, of 60", fontsize=7.8, fontweight="bold", va="top")

    ax = fig.add_axes([0.372, 0.185, 0.235, 0.720])
    for g in range(3):
        for m, level in enumerate(LEVELS):
            mine = [old.rms(d["run"]) for d in runs if group_of(d) == g and d["level"] == level]
            strip(ax, mine, g + 0.17 * (m - 2), LEVELS[level], 0.05)
            print(f"learning: {groups[g]!r} {level}: {len(mine)} runs, median {np.nanmedian(np.nan_to_num(mine, nan=old.LOST)):.2f} mm")
    ax.set(xscale="log", xlim=(0.045, 40), ylim=(2.5, -0.5), xlabel="tip error while moving (mm, rms)")
    ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.set_yticks(range(3), groups, color=INK)
    label(ax, "b", "Closed loop, 60 cases")

    ax = fig.add_axes([0.830, 0.185, 0.165, 0.720])
    shown = [d["levels"] for d in replays if d["set"] == "random" and d["vessel_known"]]
    for level, color in LEVELS.items():
        per_run = np.array([np.nanmedian(np.array([p["error_mm"] for p in levels[level]["ahead"]], float), axis=0) for levels in shown])
        ax.plot(0.1 * np.array(replays[0]["ahead"]), np.median(per_run, axis=0), "o-", color=color, lw=1.5, ms=3.5, mec="white", mew=0.5, zorder=5 if level == "parameters + offset" else 3)
    ax.set(xscale="log", yscale="log", xlabel="time ahead (s)")
    ax.set_ylabel("error of the predicted tip (mm)", labelpad=0)
    ax.set_xticks([0.1, 0.4, 1.6, 4.8], ["0.1", "0.4", "1.6", "4.8"])
    ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    label(ax, "d", "Prediction ahead")

    ax = fig.add_axes([0.624, 0.185, 0.135, 0.720])
    for g in range(3):
        for m, level in enumerate(("offset", "parameters + offset")):
            poses = [d["levels"][level]["elsewhere"] for d in replays if group_of(d) == g and d["levels"][level]["elsewhere"]]
            off = [100 * np.median([abs(e["k"][0] / e["k"][1] - 1.0) for e in run]) for run in poses]
            strip(ax, off, g + 0.34 * (m - 0.5), LEVELS[level], 0.4, 0.09)
            print(f"learning: poses never visited, {groups[g]!r} {level}: stiffness off by {np.median(off):.1f} %")
    ax.set(xscale="log", xlim=(0.35, 250), ylim=(2.5, -0.5), xlabel="error of stiffness (%)")
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.set_yticks([])
    label(ax, "c", "Poses never visited")
    for ax in fig.axes[1:]:
        ax.minorticks_off()
        if ax is not fig.axes[2]:
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
            for y in (0.5, 1.5):
                ax.axhline(y, color=GRID, lw=0.8)
    save(fig, "learning")


# ---------------------------------------------------------------------------
# 10. Contact with the wall of a vessel
# ---------------------------------------------------------------------------
def contact() -> None:
    from dual_catheter_fast import TUBE_RADII_M
    from dual_catheter_lumen_contact import AHEAD
    closed = [json.loads(f.read_text()) for f in sorted((old.FOLDER / "contact").glob("*.json"))]
    thick, levels, name = 1e3 * TUBE_RADII_M[0], ("none", "offset", "parameters + offset"), "side branch"
    fig = plt.figure(figsize=(COLUMN, 1.95))
    ax = fig.add_axes([0.095, 0.325, 0.440, 0.585])
    mine = {d["level"]: d["run"] for d in closed if (d["path"], d["truth_name"], d["vessel_known"]) == (name, "all errors", True)}
    path, run = old.tip_paths()[name], mine["parameters + offset"]
    line, flat = old.path_points(path)[0], lambda points: np.asarray(points)[..., :2]
    points, push, i = old.hardest_push(run, path)
    size = np.linalg.norm(push, axis=1)
    ax.set(xlim=(64, 119), ylim=(12.5, -32), aspect="equal", xlabel="$x$ (mm)")
    ax.set_ylabel("$y$ (mm)", labelpad=-3)
    cut(ax, old.real_vessel(run, path), run["truth"]["wall_mm"], points[size.argmax()][2])
    sides = old.outline(flat(np.vstack([run["beam_mm"][i], run["tip_mm"][48 * i]])), thick)
    ax.fill(*np.vstack([sides[0], sides[1][::-1]]).T, color=old.TUBE, lw=0, zorder=2)
    ax.plot(line[:, 0], line[:, 1], color=BAND, lw=5, zorder=4, solid_capstyle="round")
    for level in levels:
        ax.plot(*flat(mine[level]["tip_mm"]).T, color=LEVELS[level], lw=1.4 if level == levels[-1] else 0.9, zorder=6)
    for point, force in zip(points[size > 0.02], push[size > 0.02]):
        way = flat(force) / np.linalg.norm(flat(force))
        arrow(ax, flat(point) - (thick + 5.5) * way, flat(point) - thick * way, old.PUSH, 1.1, 6, zorder=8)
    ax.grid(False)
    ax.set_title("(a) Tip in the vessel")
    print(f"contact: {name}: push {size.sum():.1f} mN; tip error " + ", ".join(f"{level} {old.rms(mine[level]):.2f} mm" for level in levels))

    ax = fig.add_axes([0.665, 0.325, 0.325, 0.585])
    poses = [p for d in load("contact_slopes.json") for p in d["poses"]]
    for (what, name), color in zip((("no vessel", "without the wall"), ("vessel of the image", "wall as in the image"), ("true vessel", "true wall")), ("#D55E00", "#0B5FA5", ATTRACT)):
        here = [p[what] for p in poses if what in p]
        ahead = np.array([h["ahead_mm"] for h in here], float)
        ax.fill_between(0.1 * np.array(AHEAD), *np.nanquantile(ahead, (0.25, 0.75), axis=0), color=color, alpha=0.15, lw=0)
        ax.plot(0.1 * np.array(AHEAD), np.nanmedian(ahead, axis=0), "o-", color=color, lw=1.4, ms=3.2, mec="white", mew=0.5, label=name)
        print(f"   {name}: Jacobian {100 * np.median([h['jacobian'] for h in here]):.0f} % off, tip after 0.1 and 1.6 s {np.nanmedian(ahead[:, 0]):.2g} and {np.nanmedian(ahead[:, -1]):.2g} mm; {len(here)} poses")
    ax.legend(loc="upper left", borderaxespad=0.0, handletextpad=0.5, labelspacing=0.25, fontsize=6.6)
    ax.set(xscale="log", yscale="log", ylim=(0.004, 90), xlabel="time ahead (s)")
    ax.set_ylabel("tip error (mm)", labelpad=0)
    ax.set_xticks([0.1, 0.4, 1.6], ["0.1", "0.4", "1.6"])
    ax.set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    label(ax, "b", "Prediction")
    fig.legend(handles=[Line2D([], [], color=BAND, lw=4, label="reference"), *(Line2D([], [], color=LEVELS[k], lw=1.4, label=f"tip, {LEVEL_NAME[k][0].lower() + LEVEL_NAME[k][1:]}") for k in levels),
                        Line2D([], [], color=old.TUBE, lw=3.5, label="inner catheter"), Line2D([], [], color=old.PUSH, marker=r"$\rightarrow$", ls="", ms=8, label="push of the wall")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.1, labelspacing=0.3, fontsize=6.6)
    save(fig, "contact")


def cut(ax, line, radius, height) -> None:
    """The vessel, cut at one height."""
    x, y = np.linspace(*ax.get_xlim(), 400), np.linspace(*ax.get_ylim(), 400)
    points = np.full((400, 400, 3), float(height))
    points[..., 0], points[..., 1] = np.meshgrid(x, y)
    part = np.arange(0, len(line) - 1, 0.05)
    distance = cKDTree(np.column_stack([np.interp(part, range(len(line)), c) for c in line.T])).query(points)[0]
    ax.contourf(x, y, distance, levels=[0.0, radius], colors=["#EDF1F5"], zorder=1)
    ax.contour(x, y, distance, levels=[radius], colors=[INK], linewidths=1.3, zorder=3)


FIGURES = {f.__name__: f for f in (teaser, model, two_ways, snap, plans, loops, paths, runs, learning, contact)}

if __name__ == "__main__":
    for chosen in sys.argv[1:] or FIGURES:
        if (setup := MODEL_OF.get(chosen, "50mm")) == SETUP:
            FIGURES[chosen]()
        else:                                            # the model is that of one setting for as long as the program runs
            subprocess.run([sys.executable, __file__, chosen], env=os.environ | {"DUAL_CATHETER_SETUP": setup}, check=True)
